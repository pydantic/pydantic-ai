"""Format prompt-cache collapse notices for the `coder` plugin's footer segment and transcript."""

from rich.text import Text

from pydantic_ai_harness.warn_on_cache_busts import CacheBustDetectedEvent
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text


def _compact_tokens(count: int) -> str:
    """Round to whole thousands or tenths of a million without trailing `.0`."""
    if count >= 999_500:
        return f'{count / 1_000_000:.1f}'.removesuffix('.0') + 'm'
    if count >= 1_000:
        return f'{count / 1_000:.0f}k'
    return str(count)


def cache_footer_label(event: CacheBustDetectedEvent, *, sub_agent: bool = False) -> str:
    """Short footer notice for a prompt-cache collapse, e.g. `cache miss 0/166k`."""
    kind = 'miss' if event.cache_read_tokens == 0 else 'drop'
    label = f'cache {kind} {_compact_tokens(event.cache_read_tokens)}/{_compact_tokens(event.established_tokens)}'
    return f'sub-agent {label}' if sub_agent else label


def cache_notice_row(event: CacheBustDetectedEvent, *, sub_agent: str | None = None) -> Text:
    """Informational single-line transcript notice for a prompt-cache collapse."""
    source = 'tokens cached in an earlier turn' if event.earlier_run else 'previously cached tokens'
    model = '/'.join(part for part in (event.provider_name, event.model_name) if part)
    suffix = f' ({model})' if model else ''
    prefix = f'Prompt cache ({sub_agent}):' if sub_agent else 'Prompt cache:'
    text = (
        f'{prefix} request {event.step} reused {event.cache_read_tokens:,} of '
        f'~{event.established_tokens:,} {source}{suffix}.'
    )
    row = Text(terminal_text(text, keep=''), style=theme.color(theme.INFO))
    row.stylize('bold', 0, len('Prompt cache'))
    return row
