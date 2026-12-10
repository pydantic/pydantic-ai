"""Actionable terminal messages without changing exceptions delivered to plugins."""

from collections.abc import Iterator
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from pydantic_ai.exceptions import ModelConnectionError

_DETAIL = 200
"""Characters of each failed model's error or connection root cause to show; provider bodies can be long."""


def _shorten(text: str) -> str:
    single = ' '.join(text.split())
    return single[: _DETAIL - 3] + '...' if len(single) > _DETAIL else single


def _chain(error: BaseException) -> Iterator[BaseException]:
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or (None if current.__suppress_context__ else current.__context__)


def _connection_message(error: 'ModelConnectionError', message: str, chain: list[BaseException]) -> str:
    import httpcore
    import httpcore2
    import httpx
    import httpx2
    from websockets.exceptions import WebSocketException

    transport_errors: tuple[type[BaseException], ...] = (
        OSError,
        httpx.TransportError,
        httpx2.TransportError,
        httpcore.ConnectionNotAvailable,
        httpcore.NetworkError,
        httpcore.ProtocolError,
        httpcore.ProxyError,
        httpcore.TimeoutException,
        httpcore.UnsupportedProtocol,
        httpcore2.ConnectionNotAvailable,
        httpcore2.NetworkError,
        httpcore2.ProtocolError,
        httpcore2.ProxyError,
        httpcore2.TimeoutException,
        httpcore2.UnsupportedProtocol,
        WebSocketException,
    )
    normalized = ' '.join(message.split())
    causes = [
        text
        for current in chain[1:]
        if isinstance(current, transport_errors) and (text := ' '.join(str(current).split())) and text not in normalized
    ]
    detail = ', '.join(part for part in (f'model {error.model_name}', error.phase) if part)
    if causes:
        detail += f': {_shorten(causes[-1])}'
    return f'{message} ({detail})'


def error_message(error: BaseException) -> str:
    """Explain Codex refresh failures and Pax's rate-limit veto, including wrapped errors.

    A fallback chain or `PROVIDER@*` that failed on every model lists why each one failed, in order. A connection
    error names its model, transport phase and innermost transport cause.
    """
    from pydantic_ai.exceptions import ModelConnectionError, ModelHTTPError, ModelRateLimitError
    from pydantic_ai.providers.openai_codex import CredentialsRefreshError
    from pydantic_ai_pax.models.retry_after import retry_after_message

    if isinstance(error, BaseExceptionGroup):
        group = cast('BaseExceptionGroup[BaseException]', error)
        lines = [str(group).splitlines()[0]]
        for number, failure in enumerate(group.exceptions, start=1):
            lines.append(f'  {number}. {type(failure).__name__}: {_shorten(error_message(failure))}')
        return '\n'.join(lines)
    chain = list(_chain(error))
    for current in chain:
        if isinstance(current, ModelRateLimitError) and (veto := retry_after_message(error=current)) is not None:
            return veto
        if isinstance(current, CredentialsRefreshError):
            return (
                # The error does not say which account failed, so point to every way back in.
                'Could not refresh your Codex login. Sign in again with /login openai-codex, or press Enter on '
                'the account in /accounts, then retry your message.'
            )
    message = str(error)
    if isinstance(error, ModelConnectionError) and not isinstance(error, ModelHTTPError):
        return _connection_message(error, message, chain)
    return message
