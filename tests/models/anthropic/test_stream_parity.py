"""Every recorded streamed Anthropic response builds the same `ModelResponse` as the message the SDK accumulates from it.

`run()` streams a request whose `max_tokens` is above the SDK's non-streaming limit, which is the default for current
models, so `AnthropicStreamedResponse` must build the same response as `AnthropicModel._process_response` does for a
complete `BetaMessage`. This replays each recorded stream through both.
"""

from __future__ import annotations as _annotations

import dataclasses
import itertools
import json
from typing import Any

import httpx2
import pytest

from pydantic_ai import _utils
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import BaseToolCallPart, ModelResponse, ModelResponsePart
from pydantic_ai.models import ModelRequestParameters

from ...cassette_utils import recorded_interactions
from ...conftest import try_import

with try_import() as imports_successful:
    from anthropic import NOT_GIVEN, AsyncAnthropic, AsyncStream
    from anthropic.lib.streaming import BetaAsyncMessageStream
    from anthropic.types.beta import BetaRawMessageStreamEvent, BetaServerToolUseBlock, BetaUsage

    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider

pytestmark = pytest.mark.skipif(not imports_successful(), reason='anthropic not installed')


@pytest.fixture(scope='module')
def recorded_streams() -> dict[str, dict[str, Any]]:
    streams: dict[str, dict[str, Any]] = {}
    for name, interaction in recorded_interactions('event: message_start'):
        content = interaction['response']['body'].get('content')
        if isinstance(content, str) and 'event: message_start' in content:
            streams[name] = interaction
    # Guards against a cassette format change silently leaving nothing to compare.
    assert len(streams) > 200
    return streams


def _comparable(response: ModelResponse) -> dict[str, Any]:
    fields = {field.name: getattr(response, field.name) for field in dataclasses.fields(response)}
    del fields['timestamp']
    # A return part stamps the time it was built.
    fields['parts'] = [
        {'type': type(part).__name__, **dataclasses.asdict(part), 'timestamp': None} | _comparable_args(part)
        for part in response.parts
    ]
    return fields


def _comparable_args(part: ModelResponsePart) -> dict[str, Any]:
    # Streamed tool call args are the JSON string the deltas built, where a complete message has a dict.
    return {'args': part.args_as_dict()} if isinstance(part, BaseToolCallPart) else {}


async def _streamed_and_complete(
    interaction: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> tuple[dict[str, Any], dict[str, Any]]:
    model_name = interaction['request']['body']['content']['model']
    events = interaction['response']['body']['content'].encode()
    client = AsyncAnthropic(
        api_key='test',
        http_client=httpx2.AsyncClient(
            transport=httpx2.MockTransport(
                lambda _: httpx2.Response(200, headers={'content-type': 'text/event-stream'}, content=events)
            )
        ),
    )
    model = AnthropicModel(model_name, provider=AnthropicProvider(anthropic_client=client))
    model_request_parameters = ModelRequestParameters()

    async def open_stream() -> AsyncStream[BetaRawMessageStreamEvent]:
        return await client.beta.messages.create(model=model_name, max_tokens=1, messages=[], stream=True)

    message = await BetaAsyncMessageStream(await open_stream(), output_format=NOT_GIVEN).get_final_message()
    # The SDK's accumulator copies only the usage fields it knows from `message_delta`, so it drops the cost that
    # Pydantic AI Gateway reports there. The streamed response reads it, as `_process_response` does on a complete
    # message from the gateway, so the reference gets it back from the final `message_delta`.
    delta_usages: list[dict[str, object]] = [
        json.loads(line.removeprefix('data: '))['usage']
        for line in interaction['response']['body']['content'].splitlines()
        if line.startswith('data: ') and '"type":"message_delta"' in line.replace(' ', '')
    ]
    if gateway_usage := {
        key: value
        for key, value in (delta_usages[-1] if delta_usages else {}).items()
        if key in ('logfire_ai_gateway', 'pydantic_ai_gateway')
    }:
        message.usage = BetaUsage.model_validate({**message.usage.model_dump(), **gateway_usage})
    # Both drop a server tool call whose tool the request didn't enable, which depends on request parameters the
    # recording doesn't keep, so every server tool in the response counts as enabled.
    server_tool_names = frozenset(block.name for block in message.content if isinstance(block, BetaServerToolUseBlock))

    def enabled_server_tool_names(*_: object) -> frozenset[str]:
        return server_tool_names

    monkeypatch.setattr(model, '_get_enabled_server_tool_names', enabled_server_tool_names)
    # A `schema_enforcement_failed` recording raises on both paths in a non-structured replay, so parity is
    # the same raise rather than the same response.
    try:
        complete: dict[str, Any] = _comparable(model._process_response(message, model_request_parameters, {}))  # pyright: ignore[reportPrivateUsage]
    except UnexpectedModelBehavior:
        complete = {'raised': 'UnexpectedModelBehavior'}

    try:
        streamed_response = await model._process_streamed_response(  # pyright: ignore[reportPrivateUsage]
            _utils.PeekableAsyncStream(await open_stream()), model_request_parameters, {}
        )
        async for _ in streamed_response:
            pass
        streamed: dict[str, Any] = _comparable(streamed_response.get())
    except UnexpectedModelBehavior:
        streamed = {'raised': 'UnexpectedModelBehavior'}
    return streamed, complete


# Splits the replays across tests so that no single test carries all of them against the per-test budget.
_STRIDE = 8


# One worker runs every offset, so the cassettes are scanned once.
@pytest.mark.xdist_group(name='anthropic_stream_parity')
@pytest.mark.parametrize('offset', range(_STRIDE))
async def test_recorded_streams_match_the_complete_message(
    offset: int, recorded_streams: dict[str, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    streamed: dict[str, dict[str, Any]] = {}
    complete: dict[str, dict[str, Any]] = {}
    for name, interaction in itertools.islice(recorded_streams.items(), offset, None, _STRIDE):
        streamed[name], complete[name] = await _streamed_and_complete(interaction, monkeypatch)
    assert streamed == complete
