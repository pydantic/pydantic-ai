"""Bedrock prompt-caching regression tests.

Feature-centric file for Bedrock caching tests that pin wire-level invariants — the cacheable
tools-array prefix, cache_write/cache_read token activity across repeated requests, and the
interaction between `bedrock_cache_tool_definitions` and `toolChoice` shapes.
"""

from __future__ import annotations as _annotations

from typing import Any, Literal

import pytest
from cassetter import Cassette
from pytest_mock import MockerFixture

from pydantic_ai import Agent, CachePoint, ModelRequest, RunContext, ToolReturnPart, UserPromptPart
from pydantic_ai.messages import ModelMessage
from pydantic_ai.settings import ModelSettings

from ...cassette_utils import get_bedrock_tool_config_from_cassette, get_bedrock_tool_names_from_cassette
from ...conftest import try_import
from ..conftest import stream_bedrock_converse_mock

with try_import() as imports_successful:
    from pydantic_ai.models.bedrock import BedrockConverseModel, BedrockModelName, BedrockModelSettings
    from pydantic_ai.providers.bedrock import BedrockModelProfile, BedrockProvider


pytestmark = [
    pytest.mark.vcr,
    pytest.mark.skipif(not imports_successful(), reason='bedrock not installed'),
]


@pytest.mark.parametrize(
    'model_name,cache_tool_definitions',
    [
        pytest.param('us.anthropic.claude-sonnet-4-5-20250929-v1:0', True, id='anthropic'),
        pytest.param('us.amazon.nova-lite-v1:0', False, id='nova'),
    ],
)
@pytest.mark.moves_cache_prefix(reason='the second run restarts the same prompt, dropping the first run tool turn')
async def test_bedrock_single_tool_choice_preserves_cache(
    allow_model_requests: None,
    bedrock_provider: BedrockProvider,
    model_name: BedrockModelName,
    cache_tool_definitions: bool,
    vcr: Cassette,
):
    """Regression test for https://github.com/pydantic/pydantic-ai/issues/5672.

    Bedrock single-tool forcing must use native `toolChoice.tool` while preserving the full
    tools array, so prompt caching can read the same cacheable prefix on repeated requests.
    """
    model = BedrockConverseModel(model_name, provider=bedrock_provider)
    agent = Agent(
        model,
        system_prompt='YOU MUST USE TOOLS WHEN REQUIRED AND THEN ANSWER WITH ONLY THE TOOL RESULT.\n' * 100,
        model_settings=BedrockModelSettings(
            bedrock_cache_instructions=True,
            bedrock_cache_tool_definitions=cache_tool_definitions,
        ),
    )

    def force_catalog_lookup_before_result(ctx: RunContext) -> ModelSettings:
        called = any(
            isinstance(part, ToolReturnPart) and part.tool_name == 'catalog_lookup'
            for message in ctx.messages
            if isinstance(message, ModelRequest)
            for part in message.parts
        )
        if called:
            return ModelSettings()
        return BedrockModelSettings(tool_choice=['catalog_lookup'])

    @agent.tool_plain
    def catalog_lookup() -> str:
        return '21'

    @agent.tool_plain
    def diagnostics() -> str:  # pragma: no cover
        return 'diagnostics-ok'

    prompt = 'Call `catalog_lookup`, then answer with only its return value.'
    first = await agent.run(prompt, model_settings=force_catalog_lookup_before_result)
    assert '21' in first.output
    # Either a write or a read is acceptable on first run: the cassette may have been recorded
    # while Bedrock's prefix cache was already warm.
    assert first.usage.cache_write_tokens + first.usage.cache_read_tokens > 0

    second = await agent.run(prompt, model_settings=force_catalog_lookup_before_result)
    assert '21' in second.output
    assert second.usage.cache_read_tokens > 0

    tool_config = get_bedrock_tool_config_from_cassette(vcr)
    assert tool_config['toolChoice'] == {'tool': {'name': 'catalog_lookup'}}
    assert get_bedrock_tool_names_from_cassette(vcr) == ['catalog_lookup', 'diagnostics']
    assert any('cachePoint' in tool for tool in tool_config['tools']) is cache_tool_definitions


def _capture_converse_kwargs(mocker: MockerFixture, model: BedrockConverseModel) -> list[dict[str, Any]]:
    """Capture Converse request kwargs through the public run path, answering with a canned text response.

    Mocked because the positive live system-checkpoint path is pinned by probe (a cassette needs a live recording);
    these tests pin the offline suppression side of the wire shape.
    """
    captured: list[dict[str, Any]] = []

    def converse(**kwargs: Any) -> dict[str, Any]:
        captured.append(kwargs)
        return {
            'output': {'message': {'role': 'assistant', 'content': [{'text': 'ok'}]}},
            'stopReason': 'end_turn',
            'usage': {'inputTokens': 1, 'outputTokens': 1, 'totalTokens': 2},
        }

    stream_bedrock_converse_mock(mocker, model.client)
    mocker.patch.object(model.client, 'converse', side_effect=converse)
    return captured


async def test_bedrock_ergo_cache_instructions_only(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture
):
    """Ergo places an instruction cache point from the legacy setting; the tool-definition setting stays inert.

    Offline on purpose: this pins the suppression side of the wire shape through the public run path. Live probes
    (2026-12-21) accepted the system checkpoint and rejected tool cache points alone or combined with it, so tool
    caching stays off.
    """
    model = BedrockConverseModel('global.amazon.ergo-1.0', provider=bedrock_provider)
    agent = Agent(model, instructions='System instructions.')

    @agent.tool_plain
    def get_weather(city: str) -> str:  # pragma: no cover
        return f'Sunny in {city}'

    sent_requests = _capture_converse_kwargs(mocker, model)
    settings = BedrockModelSettings(bedrock_cache_instructions=True, bedrock_cache_tool_definitions=True)
    result = await agent.run('Hi!', model_settings=settings)
    await agent.run('Again?', message_history=result.all_messages(), model_settings=settings)

    first, second = sent_requests
    assert [block for block in first['system'] if 'cachePoint' in block] == [{'cachePoint': {'type': 'default'}}]
    assert first['toolConfig']['tools']
    assert all('cachePoint' not in tool for tool in first['toolConfig']['tools'])
    assert all('cachePoint' not in block for message in first['messages'] for block in message['content'])
    assert second['system'] == first['system']


@pytest.mark.parametrize('cache', [True, '1h', '5m'], ids=['true', '1h', '5m'])
async def test_bedrock_ergo_cache_unified_setting(
    allow_model_requests: None,
    bedrock_provider: BedrockProvider,
    mocker: MockerFixture,
    cache: Literal[True, '1h', '5m'],
):
    """The unified `cache` reaches only Ergo's instruction checkpoint, without a `ttl` even when `'1h'` is requested."""
    model = BedrockConverseModel('us.amazon.ergo-1.0', provider=bedrock_provider)
    agent = Agent(model, instructions='System instructions.')

    @agent.tool_plain
    def get_weather(city: str) -> str:  # pragma: no cover
        return f'Sunny in {city}'

    sent_requests = _capture_converse_kwargs(mocker, model)
    await agent.run('Hi!', model_settings=ModelSettings(cache=cache))

    [sent] = sent_requests
    assert [block for block in sent['system'] if 'cachePoint' in block] == [{'cachePoint': {'type': 'default'}}]
    assert sent['toolConfig']['tools']
    assert all('cachePoint' not in tool for tool in sent['toolConfig']['tools'])
    assert all('cachePoint' not in block for message in sent['messages'] for block in message['content'])


async def test_bedrock_ergo_cache_messages_and_markers_stay_inert(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture
):
    """Message checkpoints and user `CachePoint` markers stay inert for Ergo; the instruction checkpoint still sends.

    Offline on purpose, as in `test_bedrock_ergo_cache_instructions_only`: this pins suppression through the public
    run path rather than the live API.
    """
    model = BedrockConverseModel('global.amazon.ergo-1.0', provider=bedrock_provider)
    agent = Agent(model, instructions='System instructions.')
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content=['First chunk', CachePoint(ttl='5m'), 'Question'])])
    ]

    sent_requests = _capture_converse_kwargs(mocker, model)
    await agent.run(
        'Question',
        message_history=messages,
        model_settings=BedrockModelSettings(bedrock_cache_instructions=True, bedrock_cache_messages=True),
    )

    [sent] = sent_requests
    assert [block for block in sent['system'] if 'cachePoint' in block] == [{'cachePoint': {'type': 'default'}}]
    assert all('cachePoint' not in block for message in sent['messages'] for block in message['content'])


@pytest.mark.parametrize('ttl', ['5m', '1h'])
async def test_bedrock_ergo_cache_explicit_ttl_sends_no_ttl(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture, ttl: Literal['5m', '1h']
):
    """An explicit `bedrock_cache_instructions` value sends a bare cache point on Ergo, like `True`.

    Bedrock rejects a `ttl` on Ergo ("Extended TTL prompt caching is only supported for Anthropic models",
    verified live 2026-12-21, see #19018), so the provider's 30-minute default applies instead.
    """
    model = BedrockConverseModel('global.amazon.ergo-1.0', provider=bedrock_provider)
    agent = Agent(model, instructions='System instructions.')

    sent_requests = _capture_converse_kwargs(mocker, model)
    await agent.run('Hi!', model_settings=BedrockModelSettings(bedrock_cache_instructions=ttl))

    [sent] = sent_requests
    assert [block for block in sent['system'] if 'cachePoint' in block] == [{'cachePoint': {'type': 'default'}}]


async def test_bedrock_ergo_cache_instructions_streaming(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture
):
    """The streaming path sends the same Ergo instruction cache point as the non-streaming path."""
    model = BedrockConverseModel('global.amazon.ergo-1.0', provider=bedrock_provider)
    agent = Agent(model, instructions='System instructions.')

    sent_requests = _capture_converse_kwargs(mocker, model)
    async with agent.run_stream('Hi!', model_settings=BedrockModelSettings(bedrock_cache_instructions=True)) as result:
        async for _chunk in result.stream_text():
            pass

    [sent] = sent_requests
    assert [block for block in sent['system'] if 'cachePoint' in block] == [{'cachePoint': {'type': 'default'}}]


async def test_bedrock_instruction_cache_point_suppressed_when_flag_false(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture
):
    """The wire instruction gate honors an explicit `bedrock_supports_instruction_caching=False` on its own."""
    model = BedrockConverseModel(
        'us.anthropic.claude-sonnet-4-5-20250929-v1:0',
        provider=bedrock_provider,
        profile=BedrockModelProfile(
            bedrock_supports_prompt_caching=True,
            bedrock_supports_instruction_caching=False,
        ),
    )
    agent = Agent(model, instructions='System instructions.')

    sent_requests = _capture_converse_kwargs(mocker, model)
    await agent.run('Hi!', model_settings=BedrockModelSettings(bedrock_cache_instructions=True))

    [sent] = sent_requests
    assert all('cachePoint' not in block for block in sent['system'])
