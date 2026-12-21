"""Public names the compaction package removed, and the `ImportError` importing one raises."""

from __future__ import annotations

# Removed with strategies becoming `compact_history` handlers. Importing one raises an `ImportError` that says what
# replaces it, instead of Python's bare "cannot import name".
REMOVED_NAMES: dict[str, str] = {
    'CompactionStrategy': (
        'Strategies are capabilities that compact in their `compact_history(ctx, request)` hook: type a strategy as '
        '`AbstractCapability`, and implement `compact_history` instead of `compact(messages, ctx)`.'
    ),
    'SupportsFocus': (
        'A compaction request carries its focus as `CompactionRequest.focus`, which every `compact_history` hook '
        'receives: read it there instead of implementing `with_focus()`.'
    ),
}


def removed_name_error(name: str, module: str) -> ImportError:
    """The error for importing *name*, which `REMOVED_NAMES` lists, from *module*."""
    return ImportError(
        f'`{name}` was removed from `{module}`. {REMOVED_NAMES[name]} See '
        'https://pydantic.dev/docs/ai/harness/compaction/',
        name=name,
    )
