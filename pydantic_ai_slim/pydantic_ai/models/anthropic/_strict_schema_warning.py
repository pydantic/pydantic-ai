"""The warning that Anthropic's strict-schema transformation removed constraints from a tool's schema."""

from __future__ import annotations as _annotations

import warnings


class AnthropicLossyStrictSchemaWarning(UserWarning):
    """A tool sent with `strict=True` lost schema keywords in Anthropic's strict-schema transformation.

    Filter it by class, for example `warnings.simplefilter('ignore', AnthropicLossyStrictSchemaWarning)`.
    """


_REGISTRY: dict[str | tuple[str, type[Warning], int], int] = {}
"""The warning registry the strict-schema warning uses, which `warnings` keeps for its "once" filters."""

_REGISTRY_LIMIT = 256

_CLIP = 200
"""The most characters of a tool name, or of the keywords, in the warning."""


def _clip(text: str) -> str:
    return text if len(text) <= _CLIP else f'{text[:_CLIP]}...'


def warn_lossy_strict_tool(tool_name: str, removed_keywords: tuple[str, ...]) -> None:
    """Warn that `transform_schema()` removed `removed_keywords` from the strict tool `tool_name`.

    The tool name and the keywords can come from a client-submitted tool. `warnings.warn` would keep every distinct
    message in its module's registry for the life of the process, so the warning goes through a registry of its own,
    cleared when it holds too many, and the message is clipped. The control characters in a keyword are escaped.
    """
    if len(_REGISTRY) > _REGISTRY_LIMIT:
        _REGISTRY.clear()
    keywords = _clip(', '.join(f'`{keyword.encode("unicode_escape").decode("ascii")}`' for keyword in removed_keywords))
    warnings.warn_explicit(
        f'Tool {_clip(repr(tool_name))}: the schema keywords {keywords} were removed or moved into the description by '
        "Anthropic's strict-schema transformation, so the model may not enforce them.",
        AnthropicLossyStrictSchemaWarning,
        filename=__file__,
        lineno=0,
        module=__name__,
        registry=_REGISTRY,
    )
