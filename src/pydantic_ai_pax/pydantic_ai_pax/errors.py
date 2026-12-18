"""Actionable terminal messages without changing exceptions delivered to plugins."""

import re
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from pydantic_ai.exceptions import ModelConnectionError

_DETAIL = 200
"""Characters of each failed model's error or connection root cause to show; provider bodies can be long."""


def _shorten(text: str) -> str:
    single = ' '.join(text.split())
    return single[: _DETAIL - 3] + '...' if len(single) > _DETAIL else single


def _connection_message(*, error: 'ModelConnectionError', chain: list[BaseException]) -> str:
    """Format a connection error with its model, phase and innermost OS/transport cause.

    Only OS errors and exceptions from the transport packages (`httpx`, `httpx2`, `httpcore`, `httpcore2`,
    `websockets`) show their message text, so SDK/provider wrapper text (which may embed credential
    material) stays hidden. This is a plain package filter, not core's `_TRANSPORT_PHASES` pairs.
    """
    from pydantic_ai.models._transport_errors import redact_echoed_header_value

    # In-tree providers redact their own message; a third-party model may build it from raw transport text.
    message = redact_echoed_header_value(str(error))
    normalized = ' '.join(message.split())
    causes = [
        text
        for current in chain[1:]
        if (
            isinstance(current, OSError)
            or type(current).__module__.partition('.')[0] in {'httpx', 'httpx2', 'httpcore', 'httpcore2', 'websockets'}
        )
        and (text := redact_echoed_header_value(' '.join(str(current).split())))
        and text not in normalized
    ]
    detail = f'model {error.model_name}' + (f', {error.phase}' if error.phase else '')
    if causes:
        detail += f': {_shorten(causes[-1])}'
    return f'{message} ({detail})'


def _missing_key_message(error: BaseException) -> str | None:
    """Pax's advice when a provider has no API key, or `None` for any other error.

    Core's message is advice for code, such as `OpenAIProvider(api_key=...)` or the keyless test model; in Pax a key
    is saved with `/keys`.
    """
    from pydantic_ai.exceptions import UserError
    from pydantic_ai.providers import missing_api_key_error

    if not isinstance(error, UserError) or not str(error).endswith(str(missing_api_key_error('')).strip()):
        return None
    found = re.search(r'Set the `(\w+)` environment variable', str(error))
    variable = f' or set `{found[1]}`' if found else ''
    return (
        f'No API key for this model. Save one with /keys{variable}, or use /login or /model add for another provider.'
    )


def _advice(chain: list[BaseException]) -> str | None:
    """Pax's own advice for the first error in `chain` it has advice for, or `None`."""
    from pydantic_ai.exceptions import ModelRateLimitError
    from pydantic_ai.providers.openai_codex import CredentialsRefreshError
    from pydantic_ai_pax.models.retry_after import retry_after_message

    for current in chain:
        if (advice := _missing_key_message(current)) is not None:
            return advice
        if isinstance(current, ModelRateLimitError) and (veto := retry_after_message(error=current)) is not None:
            return veto
        if isinstance(current, CredentialsRefreshError):
            return (
                # The error does not say which account failed, so point to every way back in.
                'Could not refresh your Codex login. Sign in again with /login openai-codex, or press Enter on '
                'the account in /accounts, then retry your message.'
            )
    return None


def error_message(error: BaseException) -> str:
    """Explain Codex refresh failures and Pax's rate-limit veto, including wrapped errors.

    A fallback chain or `PROVIDER@*` that failed on every model lists why each one failed, in order. A connection
    error names its model, transport phase and innermost transport cause.
    """
    from pydantic_ai.exceptions import ModelConnectionError, ModelHTTPError
    from pydantic_ai.models._transport_errors import redact_echoed_header_value

    if isinstance(error, BaseExceptionGroup):
        group = cast('BaseExceptionGroup[BaseException]', error)
        lines = [redact_echoed_header_value(str(group).splitlines()[0])]
        for number, failure in enumerate(group.exceptions, start=1):
            lines.append(f'  {number}. {type(failure).__name__}: {_shorten(error_message(failure))}')
        return '\n'.join(lines)
    chain: list[BaseException] = []
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(current)
        current = current.__cause__ or (None if current.__suppress_context__ else current.__context__)
    if (advice := _advice(chain)) is not None:
        return advice
    if isinstance(error, ModelConnectionError) and not isinstance(error, ModelHTTPError):
        return _connection_message(error=error, chain=chain)
    message = str(error)
    if isinstance(error, ModelHTTPError) and isinstance(error.body, str):
        # A raw text body is often a gateway's whole HTML page; a parsed JSON body holds the provider's message.
        message = message.replace(f'body: {error.body}', f'body: {_shorten(error.body)}', 1)
    return redact_echoed_header_value(message)
