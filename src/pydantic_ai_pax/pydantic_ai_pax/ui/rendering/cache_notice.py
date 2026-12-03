"""Format prompt-cache collapse notices for the footer and transcript."""

from rich.text import Text

from pydantic_ai_harness.warn_on_cache_busts import CacheBustDetectedEvent
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.status import compact_tokens
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text


def cache_footer_label(event: CacheBustDetectedEvent, *, subagent: bool = False) -> str:
    """Short footer notice for a prompt-cache collapse, e.g. `cache miss 0/166k`."""
    kind = 'miss' if event.cache_read_tokens == 0 else 'drop'
    label = f'cache {kind} {compact_tokens(event.cache_read_tokens)}/{compact_tokens(event.established_tokens)}'
    return f'sub-agent {label}' if subagent else label


def cache_notice_text(event: CacheBustDetectedEvent, *, subagent: str | None = None) -> str:
    """Full single-line transcript notice for a prompt-cache collapse."""
    source = 'tokens cached in an earlier turn' if event.earlier_run else 'previously cached tokens'
    model = '/'.join(part for part in (event.provider_name, event.model_name) if part)
    suffix = f' ({model})' if model else ''
    prefix = f'Prompt cache ({subagent}):' if subagent else 'Prompt cache:'
    return (
        f'{prefix} request {event.step} reused {event.cache_read_tokens:,} of '
        f'~{event.established_tokens:,} {source}{suffix}.'
    )


def cache_notice_row(event: CacheBustDetectedEvent, *, subagent: str | None = None) -> Text:
    """Muted transcript line for a prompt-cache collapse."""
    return Text(terminal_text(cache_notice_text(event, subagent=subagent), keep=''), style=theme.color(theme.MUTED))
