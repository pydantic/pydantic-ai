"""Provider failures remain recoverable without exposing nested authentication payloads.

Not VCR tests: cassettes record HTTP exchanges with a provider, so local transport
failures, credential-refresh chains, and synthetic cause or group combinations cannot
be recorded on demand.
"""

import io
from pathlib import Path

import httpcore2
import httpx
import httpx2
import pytest
from anthropic import RateLimitError
from httpx2 import Request, Response
from openai import APIConnectionError
from rich.console import Console
from websockets.exceptions import ProtocolError as WebSocketProtocolError

from pydantic_ai import Agent, ModelRequestContext, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import (
    FallbackExceptionGroup,
    ModelAPIError,
    ModelConnectionError,
    ModelHTTPError,
    ModelRateLimitError,
    ModelTimeoutError,
    TransportPhase,
    UserError,
)
from pydantic_ai.models import override_allow_model_requests
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.gateway import gateway_provider
from pydantic_ai.providers.groq import GroqProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.openai_codex import CredentialsPersistenceError, CredentialsRefreshError
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_pax import chat
from pydantic_ai_pax.cli import headless
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.errors import error_message
from pydantic_ai_pax.models.retry_after import limit_response_retry_after
from pydantic_ai_pax.plugins import TurnStart
from pydantic_ai_pax.runtime.session_runtime import create_shell
from tests.pax.test_app_edges import inputs


@pytest.mark.parametrize('mode', ['interactive', 'headless'])
@pytest.mark.parametrize('chain', ['direct', 'cause', 'context', 'suppressed', 'cycle', 'network', 'persistence'])
async def test_provider_error_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], mode: str, chain: str
) -> None:
    refresh = CredentialsRefreshError('refresh_token_expired: private-token-response')
    error: Exception = ModelAPIError(model_name='test', message='Connection error.')
    if chain == 'direct':
        error = refresh
    elif chain == 'persistence':
        error = CredentialsPersistenceError('Credential storage is locked')
    elif chain == 'cycle':
        error.__cause__ = error
    else:
        connection = APIConnectionError(request=Request('POST', 'https://chatgpt.com/backend-api/codex/responses'))
        error.__cause__ = connection
        if chain == 'cause':
            connection.__cause__ = refresh
        elif chain in ('context', 'suppressed'):
            connection.__context__ = refresh
            connection.__suppress_context__ = chain == 'suppressed'
        else:
            connection.__cause__ = OSError('Network unreachable')

    class Failure(AbstractCapability[None]):
        async def before_model_request(
            self, ctx: RunContext[None], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            raise error

    agent = Agent(TestModel(), deps_type=type(None), capabilities=[Failure()])
    store = SettingsStore(tmp_path / 'config.db')
    if mode == 'headless':
        monkeypatch.setattr(headless, 'create_agent', lambda: agent)
        monkeypatch.setattr(headless, 'STOCK_PLUGINS', ())
        assert (
            await headless.run_headless(
                text='hi there', settings=Settings(model='test'), store=store, project=ProjectSettings()
            )
            == 1
        )
        captured = capsys.readouterr()
        assert captured.out == ''
        output = captured.err
    else:
        inputs(monkeypatch, ['hi there', '/exit'])
        stream = io.StringIO()
        await chat(agent, deps=None, store=store, console=Console(file=stream, width=160))
        output = stream.getvalue()
        assert 'Goodbye.' in output
        assert 'Retained history may include partial progress' in output
        assert 'Done in' not in output

    if chain in ('direct', 'cause', 'context'):
        assert 'Could not refresh your Codex login.' in output
        assert '/login openai-codex' in output
        assert 'Connection error.' not in output
    else:
        assert '/login openai-codex' not in output
        assert ('Credential storage is locked' if chain == 'persistence' else 'Connection error.') in output
    assert 'private-token-response' not in output
    saved = await SqliteSessionStore(database=tmp_path / 'sessions.db').listing()
    assert len(saved) == 1
    assert saved[0].outcome == 'failed'


@pytest.mark.parametrize('mode', ['interactive', 'headless'])
async def test_missing_api_key_points_at_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], mode: str
) -> None:
    """Not a VCR test: the provider raises for the missing key before any request is sent."""

    class NoKey(AbstractCapability[None]):
        async def before_model_request(
            self, ctx: RunContext[None], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            # Core's own error, so a change to its wording fails here rather than reaching users unnoticed.
            OpenAIProvider()
            raise AssertionError('OpenAIProvider() should raise without OPENAI_API_KEY')  # pragma: no cover

    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    agent = Agent(TestModel(), deps_type=type(None), capabilities=[NoKey()])
    store = SettingsStore(tmp_path / 'config.db')
    if mode == 'headless':
        monkeypatch.setattr(headless, 'create_agent', lambda: agent)
        monkeypatch.setattr(headless, 'STOCK_PLUGINS', ())
        settings = Settings(model='test')
        assert await headless.run_headless(text='hi', settings=settings, store=store, project=ProjectSettings()) == 1
        output = capsys.readouterr().err
    else:
        inputs(monkeypatch, ['hi', '/exit'])
        stream = io.StringIO()
        await chat(agent, deps=None, store=store, console=Console(file=stream, width=200))
        output = stream.getvalue()
    output = ' '.join(output.split())
    assert (
        'No API key for this model. Save one with /keys or set `OPENAI_API_KEY`, or use /login or /model add for '
        'another provider.'
    ) in output
    assert "Agent('test')" not in output and 'OpenAIProvider(api_key=' not in output


def test_missing_key_advice_for_providers_without_core_hint_and_other_user_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Groq, Mistral, DeepSeek and others raise a plain `UserError` in the same words, without core's test-model hint.
    # The errors come from the providers themselves, so a change to their wording fails here.
    """Not a VCR test: the providers raise for the missing key when built, before any request."""
    for name in ('GROQ_API_KEY', 'PYDANTIC_AI_GATEWAY_API_KEY', 'PAIG_API_KEY'):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(UserError) as groq:
        GroqProvider()
    assert error_message(groq.value) == (
        'No API key for this model. Save one with /keys or set `GROQ_API_KEY`, or use /login or /model add for '
        'another provider.'
    )
    with pytest.raises(UserError) as gateway:
        gateway_provider('openai')
    assert error_message(gateway.value) == (
        'No API key for this model. Save one with /keys or set `PYDANTIC_AI_GATEWAY_API_KEY`, or use /login or '
        '/model add for another provider.'
    )
    assert error_message(UserError('Unknown model: nope')) == 'Unknown model: nope'


def connection_error(
    *causes: BaseException,
    message: str = 'Connection error.',
    phase: TransportPhase | None = 'connect',
    cls: type[ModelConnectionError] = ModelConnectionError,
) -> ModelConnectionError:
    error = cls(model_name='gpt-x', message=message, phase=phase)
    current: BaseException = error
    for cause in causes:
        current.__cause__ = cause
        current = cause
    return error


def http_timeout_error() -> ModelHTTPError:
    error = ModelHTTPError.for_category(ModelTimeoutError, status_code=408, model_name='gpt-x', body='timed out')
    error.__cause__ = OSError('raw body')
    return error


@pytest.mark.parametrize(
    'error, expected',
    [
        (
            connection_error(
                APIConnectionError(request=Request('POST', 'http://127.0.0.1:9/v1/chat/completions')),
                ConnectionRefusedError(111, "Connect call failed ('127.0.0.1', 9)"),
            ),
            "Connection error. (model gpt-x, connect: [Errno 111] Connect call failed ('127.0.0.1', 9))",
        ),
        (
            connection_error(OSError('Network unreachable'), phase=None),
            'Connection error. (model gpt-x: Network unreachable)',
        ),
        (connection_error(OSError('Connection error.')), 'Connection error. (model gpt-x, connect)'),
        (
            connection_error(OSError('Connection refused'), message='WebSocket connection failed: Connection refused'),
            'WebSocket connection failed: Connection refused (model gpt-x, connect)',
        ),
        (connection_error(OSError()), 'Connection error. (model gpt-x, connect)'),
        (
            connection_error(OSError('407 Proxy Authentication Required'), OSError()),
            'Connection error. (model gpt-x, connect: 407 Proxy Authentication Required)',
        ),
        (
            connection_error(OSError('proxy refused'), OSError('Connection reset by peer')),
            'Connection error. (model gpt-x, connect: Connection reset by peer)',
        ),
        (connection_error(), 'Connection error. (model gpt-x, connect)'),
        (
            connection_error(OSError('line 1\n' + 'x' * 250)),
            f'Connection error. (model gpt-x, connect: line 1 {"x" * 190}...)',
        ),
        (
            connection_error(
                httpcore2.RemoteProtocolError('Server disconnected without sending a response.'),
                phase='read',
            ),
            'Connection error. (model gpt-x, read: Server disconnected without sending a response.)',
        ),
        (
            connection_error(WebSocketProtocolError('invalid status line'), phase='connect'),
            'Connection error. (model gpt-x, connect: invalid status line)',
        ),
        (
            connection_error(OSError(), message='Request timed out.', phase='read', cls=ModelTimeoutError),
            'Request timed out. (model gpt-x, read)',
        ),
        (
            http_timeout_error(),
            'status_code: 408, model_name: gpt-x, body: timed out',
        ),
    ],
)
def test_connection_error_names_model_and_root_cause(error: ModelAPIError, expected: str) -> None:
    assert error_message(error) == expected


def test_connection_error_omits_non_transport_causes() -> None:
    credential_error = RuntimeError('credential-process-stderr: AWS_SECRET_ACCESS_KEY=private-aws-secret')
    aws_failure = connection_error(
        credential_error,
        message='Failed to retrieve AWS credentials (`CredentialRetrievalError`)',
        phase=None,
    )
    rendered_aws = error_message(aws_failure)
    assert rendered_aws == 'Failed to retrieve AWS credentials (`CredentialRetrievalError`) (model gpt-x)'
    assert 'private-aws-secret' not in rendered_aws

    context_failure = connection_error(APIConnectionError(request=Request('POST', 'https://example.test')))
    assert context_failure.__cause__ is not None
    context_failure.__cause__.__context__ = ValueError('handler-state: private-context-payload')
    rendered_context = error_message(context_failure)
    assert rendered_context == 'Connection error. (model gpt-x, connect)'
    assert 'private-context-payload' not in rendered_context


async def test_connection_error_precedence_and_group() -> None:
    response = Response(
        429, headers={'retry-after': '120'}, request=Request('POST', 'https://api.anthropic.com/v1/messages')
    )
    await limit_response_retry_after(response)
    sdk_limit = RateLimitError('rate limited', response=response, body=None)

    rate_limit = ModelRateLimitError(model_name='claude-x', message='429')
    rate_limit.__cause__ = sdk_limit
    wrapped_rate_limit = connection_error(rate_limit)
    assert 'Claude Code rate limit (HTTP 429)' in error_message(wrapped_rate_limit)

    rate_limit_wrapping_connection = ModelRateLimitError(model_name='claude-x', message='429')
    rate_limit_wrapping_connection.__cause__ = sdk_limit
    sdk_limit.__cause__ = connection_error(OSError('reset'))
    assert 'Claude Code rate limit (HTTP 429)' in error_message(rate_limit_wrapping_connection)

    refresh = CredentialsRefreshError('refresh_token_expired: private-token-response')
    wrapped_refresh = connection_error(refresh)
    assert 'Could not refresh your Codex login.' in error_message(wrapped_refresh)
    assert 'private-token-response' not in error_message(wrapped_refresh)

    suppressed = connection_error(APIConnectionError(request=Request('POST', 'https://example.test')))
    assert suppressed.__cause__ is not None
    suppressed.__cause__.__context__ = refresh
    suppressed.__cause__.__suppress_context__ = True
    assert error_message(suppressed) == 'Connection error. (model gpt-x, connect)'

    group = FallbackExceptionGroup(
        'All models from FallbackModel failed',
        [connection_error(ConnectionRefusedError(111, "Connect call failed ('127.0.0.1', 9)"))],
    )
    lines = error_message(group).splitlines()
    assert lines[1] == (
        "  1. ModelConnectionError: Connection error. (model gpt-x, connect: [Errno 111] Connect call failed ('127.0.0.1', 9))"
    )


async def test_connection_error_preserves_turn_end_exception(tmp_path: Path) -> None:
    def fail(request: Request) -> Response:
        raise httpx2.ConnectError('All connection attempts failed')

    stream = io.StringIO()
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(fail)) as client:
        model = OpenAIChatModel(
            'gpt-x',
            provider=OpenAIProvider(api_key='test', http_client=client),
            settings={'max_retries': 0},
        )
        shell = create_shell(
            Agent(model),
            deps=None,
            plugins=(),
            usage_limits=None,
            console=Console(file=stream, width=200),
            settings=Settings(model=None, code_mode=False, session_namer=False),
            store=SettingsStore(tmp_path / 'config.db'),
            builtin_plugins=(),
            project=ProjectSettings(),
        )
        try:
            with override_allow_model_requests(True):
                ended = await shell.run_turn(TurnStart(text='hi'))
        finally:
            await shell.close('exit')
    output = ' '.join(stream.getvalue().split())
    assert 'ModelConnectionError: Connection error. (model gpt-x, connect: All connection attempts failed)' in output
    assert ended.outcome == 'failed'
    assert isinstance(ended.error, ModelConnectionError)
    assert str(ended.error) == 'Connection error.'
    assert isinstance(ended.error.__cause__, APIConnectionError)


@pytest.mark.parametrize(
    'echoed',
    ["b'Bearer malformedVALUE9f3a2b'", '"Bearer malformedVALUE9f3a2b"', "b'Bearer malformedVALUE9f3a2b\\'x\"y'"],
)
def test_connection_error_redacts_header_value_in_transport_cause(echoed: str) -> None:
    error = connection_error(OSError(f'Illegal header value {echoed}'))
    rendered = error_message(error)
    assert rendered == "Connection error. (model gpt-x, connect: Illegal header value '[redacted]')"
    assert 'malformedVALUE9f3a2b' not in rendered


def test_connection_error_redacts_header_value_before_shortening() -> None:
    secret = 'Bearer SI_SECRET_TOKEN_' + 'A' * 400
    error = connection_error(OSError(f"Illegal header value b'{secret}'"))
    rendered = error_message(error)
    assert rendered == "Connection error. (model gpt-x, connect: Illegal header value '[redacted]')"
    assert 'SI_SECRET_TOKEN' not in rendered


def test_raw_transport_error_redacts_header_value() -> None:
    error = httpx2.LocalProtocolError("Illegal header value b'Bearer malformedVALUE9f3a2b'")
    rendered = error_message(error)
    assert rendered == "Illegal header value '[redacted]'"
    assert 'malformedVALUE9f3a2b' not in rendered


ECHO = "Illegal header value b'Bearer malformedVALUE9f3a2b'"
REDACTED = "Illegal header value '[redacted]'"
BEDROCK_MESSAGE = f'An HTTP Client raised an unhandled exception: {ECHO.replace("Illegal", "Invalid")}'


@pytest.mark.parametrize(
    'cause, message, expected',
    [
        pytest.param(
            httpx2.LocalProtocolError(ECHO),
            str(httpx2.LocalProtocolError(ECHO)),
            f'{REDACTED} (model gpt-x, connect)',
            id='third-party-raw-message-and-cause',
        ),
        pytest.param(
            httpx.LocalProtocolError(ECHO),
            REDACTED,
            f'{REDACTED} (model gpt-x, connect)',
            id='redacted-message-raw-cause',
        ),
        pytest.param(
            ValueError(BEDROCK_MESSAGE),
            BEDROCK_MESSAGE,
            f'An HTTP Client raised an unhandled exception: {REDACTED.replace("Illegal", "Invalid")} (model gpt-x, connect)',
            id='third-party-raw-message-invalid-wording',
        ),
    ],
)
def test_connection_error_renders_a_rejected_header_value_once_and_redacted(
    cause: BaseException, message: str, expected: str
) -> None:
    """The echo can be in the error's own message, its cause, or both; it renders redacted and not twice."""
    assert error_message(connection_error(cause, message=message)) == expected


def test_group_message_redacts_a_rejected_header_value() -> None:
    group = ExceptionGroup(f'failed: {ECHO}', [ValueError('x')])
    assert error_message(group).splitlines()[0] == f'failed: {REDACTED} (1 sub-exception)'


def test_http_error_shortens_a_raw_text_body_but_keeps_a_parsed_one() -> None:
    """Not a VCR test: it formats error objects built in the test, with no request."""
    page = '<html><body>' + '<div>Bad gateway</div>' * 500 + '</body></html>'
    rendered = error_message(ModelHTTPError(502, 'gpt-x', body=page))
    assert rendered.startswith('status_code: 502, model_name: gpt-x, body: <html><body><div>Bad gateway</div>')
    assert rendered.endswith('...')
    assert len(rendered) == len('status_code: 502, model_name: gpt-x, body: ') + 200
    parsed = {
        'error': {'type': 'invalid_request_error', 'message': 'messages.1: ' + 'tool_use ids must be unique. ' * 10}
    }
    assert (
        error_message(ModelHTTPError(400, 'gpt-x', body=parsed))
        == f'status_code: 400, model_name: gpt-x, body: {parsed}'
    )
    # Redacted before it is shortened, which would cut the closing quote the redaction matches.
    echoed = f"Illegal header value b'Bearer SI_SECRET_TOKEN_{'A' * 400}'"
    rendered = error_message(ModelHTTPError(400, 'gpt-x', body=echoed))
    assert rendered == "status_code: 400, model_name: gpt-x, body: Illegal header value '[redacted]'"
