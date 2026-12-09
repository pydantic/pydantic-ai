"""The history a durable model unit is given: without what a server-side compaction made the request drop anyway.

`Model._durable_unit_messages` drops the history before a compaction boundary before the durable unit's input is
built (see `tests/durable_exec` for the engines). The request the adapter builds inside the unit has to be the one it
builds from the whole history, so each case here sends both histories to the adapter and compares the requests it
sent and the responses it returned. These are unit tests against mock clients rather than recordings because what
they pin is that two requests are identical, which a cassette matched on method and path can't show.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import pytest

from pydantic_ai import (
    BinaryContent,
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    ModelSettingsDeltaPart,
    NativeToolCallPart,
    RetryFeedbackPart,
    RetryInfo,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UploadedFile,
    UserPromptPart,
)
from pydantic_ai.messages import STANDING_PROMPT_PLANTED_KEY, ToolSearchReturnPart
from pydantic_ai.models import (
    Model,
    ModelRequestParameters,
    _trim_messages_before_summary,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.instrumented import InstrumentedModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.native_tools import CodeExecutionTool
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition

from ..conftest import try_import

with try_import() as imports_successful:
    from anthropic import AsyncAnthropic
    from anthropic.types.beta import BetaTextBlock, BetaUsage
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText
    from openai.types.responses.response_output_message import Content

    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.models.openai import OpenAIResponsesModel
    from pydantic_ai.providers.anthropic import AnthropicProvider
    from pydantic_ai.providers.openai import OpenAIProvider

    from .mock_openai import MockOpenAIResponses, get_mock_responses_kwargs, response_message
    from .test_anthropic import MockAnthropic, completion_message, get_mock_chat_completion_kwargs

pytestmark = pytest.mark.skipif(not imports_successful(), reason='openai or anthropic not installed')

Provider = Literal['openai', 'anthropic']


def _tools() -> ModelRequestParameters:
    return ModelRequestParameters(
        function_tools=[ToolDefinition(name='read_log', parameters_json_schema={'type': 'object', 'properties': {}})]
    )


def _compaction_part(provider: Provider, **details: Any) -> CompactionPart:
    if provider == 'openai':
        return CompactionPart(
            id='cmp_1', provider_name='openai', provider_details={'encrypted_content': 'gAAAAB-enc', **details}
        )
    return CompactionPart(content='The log was read; it held nothing unusual.', provider_name='anthropic')


def _history(
    provider: Provider,
    *,
    compaction: Provider | None = None,
    opening: list[SystemPromptPart] | None = None,
    dropped_request: list[ModelRequestPart] | None = None,
    dropped_response: list[ModelResponsePart] | None = None,
    response_details: dict[str, Any] | None = None,
    compaction_details: dict[str, Any] | None = None,
    kept_request: list[ModelRequestPart] | None = None,
) -> list[ModelMessage]:
    """A tool call before a server-side compaction, and a question after it."""
    return [
        ModelRequest(
            parts=[*(opening or [SystemPromptPart('Be brief.')]), UserPromptPart('Read the log.')],
            instructions='Answer in English.',
        ),
        ModelResponse(
            parts=[ThinkingPart('Reading it.'), ToolCallPart('read_log', {}, tool_call_id='call_1')]
            + (dropped_response or []),
            provider_name=provider,
            model_name='model',
            provider_details=response_details,
        ),
        ModelRequest(
            parts=[ToolReturnPart('read_log', 'line\n' * 2000, tool_call_id='call_1'), *(dropped_request or [])]
        ),
        ModelResponse(
            parts=[
                TextPart('Nothing unusual.'),
                _compaction_part(compaction or provider, **(compaction_details or {})),
                TextPart('Anything else?'),
            ],
            provider_name=provider,
            model_name='model',
        ),
        ModelRequest(parts=[*(kept_request or []), UserPromptPart('Summarize it again.')]),
    ]


@dataclass(frozen=True)
class Case:
    id: str
    provider: Provider
    history: Callable[[], list[ModelMessage]]
    trims: bool
    """Whether the durable unit is given less than the whole history."""
    settings: ModelSettings = field(default_factory=lambda: cast(ModelSettings, {}))
    parameters: ModelRequestParameters = field(default_factory=_tools)


CASES = [
    Case('openai-plain', 'openai', lambda: _history('openai'), trims=True),
    Case(
        'openai-retry-feedback',
        'openai',
        lambda: _history(
            'openai', dropped_request=[RetryFeedbackPart('Read it again.', retry=RetryInfo(cause='model_retry'))]
        ),
        trims=True,
    ),
    Case(
        'openai-tool-return-file',
        'openai',
        lambda: _history(
            'openai',
            dropped_request=[
                ToolReturnPart(
                    'read_log',
                    ['see the chart', BinaryContent(b'\x89PNG', media_type='image/png')],
                    tool_call_id='call_2',
                )
            ],
        ),
        trims=False,
    ),
    Case(
        'anthropic-retry-feedback',
        'anthropic',
        lambda: _history(
            'anthropic', dropped_request=[RetryFeedbackPart('Read it again.', retry=RetryInfo(cause='model_retry'))]
        ),
        trims=True,
    ),
    Case(
        'anthropic-tool-return-file',
        'anthropic',
        lambda: _history(
            'anthropic',
            dropped_request=[
                ToolReturnPart(
                    'read_log',
                    ['see the chart', BinaryContent(b'\x89PNG', media_type='image/png')],
                    tool_call_id='call_2',
                )
            ],
        ),
        trims=False,
    ),
    Case(
        'openai-standing-prompt-planted',
        'openai',
        lambda: _history('openai', compaction_details={STANDING_PROMPT_PLANTED_KEY: True}),
        trims=True,
    ),
    Case(
        'openai-dynamic-standing-prompt',
        'openai',
        lambda: _history('openai', opening=[SystemPromptPart('Today is Monday.', dynamic_ref='today')]),
        trims=True,
    ),
    Case('openai-foreign-compaction', 'openai', lambda: _history('openai', compaction='anthropic'), trims=False),
    Case(
        'anthropic-context-element',
        'anthropic',
        lambda: _history('anthropic', dropped_request=[SystemPromptPart('Weather: sunny.', context_id='weather')]),
        trims=False,
    ),
    Case(
        'anthropic-request-scoped-prompt',
        'anthropic',
        lambda: _history('anthropic', dropped_request=[SystemPromptPart('Answer this one tersely.', scope='request')]),
        trims=False,
    ),
    Case(
        'anthropic-opening-context-element',
        'anthropic',
        lambda: _history(
            'anthropic',
            opening=[SystemPromptPart('Be brief.'), SystemPromptPart('Weather: sunny.', context_id='weather')],
        ),
        trims=True,
    ),
    Case(
        'openai-previous-response-id',
        'openai',
        lambda: _history('openai'),
        trims=False,
        settings=cast(ModelSettings, {'openai_previous_response_id': 'auto'}),
    ),
    Case(
        'openai-conversation-id',
        'openai',
        lambda: _history('openai'),
        trims=False,
        settings=cast(ModelSettings, {'openai_conversation_id': 'auto'}),
    ),
    Case(
        'openai-websocket',
        'openai',
        lambda: _history('openai'),
        trims=False,
        settings=cast(ModelSettings, {'openai_transport': 'websocket'}),
    ),
    Case(
        'openai-uploaded-file',
        'openai',
        lambda: _history(
            'openai',
            dropped_request=[UserPromptPart(['See', UploadedFile(file_id='file-1', provider_name='openai')])],
        ),
        trims=False,
    ),
    Case(
        'openai-native-tool',
        'openai',
        lambda: _history(
            'openai',
            dropped_response=[NativeToolCallPart('web_search', {'query': 'logs'}, provider_name='openai')],
        ),
        trims=False,
    ),
    Case('anthropic-plain', 'anthropic', lambda: _history('anthropic'), trims=True),
    Case(
        'anthropic-standing-prompts',
        'anthropic',
        lambda: _history(
            'anthropic',
            opening=[SystemPromptPart('Be brief.'), SystemPromptPart('Today is Monday.', dynamic_ref='today')],
        ),
        trims=True,
    ),
    Case('anthropic-foreign-compaction', 'anthropic', lambda: _history('anthropic', compaction='openai'), trims=False),
    Case(
        'anthropic-container',
        'anthropic',
        lambda: _history('anthropic', response_details={'container_id': 'container_1'}),
        trims=False,
        parameters=ModelRequestParameters(native_tools=[CodeExecutionTool()]),
    ),
    Case(
        'anthropic-thread',
        'anthropic',
        lambda: _history('anthropic'),
        trims=False,
        settings=cast(ModelSettings, {'anthropic_previous_message_id': 'auto'}),
    ),
    Case(
        'anthropic-uploaded-file',
        'anthropic',
        lambda: _history(
            'anthropic',
            dropped_request=[UserPromptPart(['See', UploadedFile(file_id='file-1', provider_name='anthropic')])],
        ),
        trims=False,
    ),
    Case(
        'anthropic-tool-search',
        'anthropic',
        lambda: _history(
            'anthropic',
            dropped_request=[ToolSearchReturnPart(content={'discovered_tools': []}, tool_call_id='search_1')],
        ),
        trims=False,
    ),
    Case(
        'anthropic-legacy-tool-search',
        'anthropic',
        lambda: _history(
            'anthropic',
            dropped_request=[
                ToolReturnPart('search_tools', 'found', tool_call_id='search_1', metadata={'discovered_tools': []})
            ],
        ),
        trims=False,
    ),
    Case(
        'anthropic-settings-change',
        'anthropic',
        lambda: _history('anthropic', dropped_request=[ModelSettingsDeltaPart(settings={'thinking': 'low'})]),
        trims=False,
    ),
    Case(
        'openai-summary-after-compaction',
        'openai',
        lambda: _history('openai', kept_request=[CompactionPart(content='The log was read.')]),
        trims=True,
    ),
    Case(
        'anthropic-summary-after-compaction',
        'anthropic',
        lambda: _history('anthropic', kept_request=[CompactionPart(content='The log was read.')]),
        trims=True,
    ),
    Case(
        'anthropic-summary-before-compaction',
        'anthropic',
        lambda: _history('anthropic', dropped_request=[CompactionPart(content='The log was read.')]),
        trims=False,
    ),
    Case(
        'anthropic-mid-conversation-dynamic-prompt',
        'anthropic',
        lambda: _history('anthropic', dropped_request=[SystemPromptPart('Now 10:00.', dynamic_ref='clock')]),
        trims=False,
    ),
]


def _openai_model() -> OpenAIResponsesModel:
    output = ResponseOutputMessage(
        id='msg_1',
        content=cast(list[Content], [ResponseOutputText(text='ok', type='output_text', annotations=[])]),
        role='assistant',
        status='completed',
        type='message',
    )
    client = MockOpenAIResponses.create_mock([response_message([output]), response_message([output])])
    return OpenAIResponsesModel('gpt-5.2', provider=OpenAIProvider(openai_client=client))


def _anthropic_model() -> AnthropicModel:
    message = completion_message([BetaTextBlock(text='ok', type='text')], BetaUsage(input_tokens=1, output_tokens=1))
    client = MockAnthropic.create_mock([message, message])
    return AnthropicModel('claude-sonnet-4-6', provider=AnthropicProvider(anthropic_client=client))


def _sent(model: Model) -> list[dict[str, Any]]:
    if isinstance(model, OpenAIResponsesModel):
        return get_mock_responses_kwargs(model.client)
    assert isinstance(model, AnthropicModel)
    return get_mock_chat_completion_kwargs(cast(AsyncAnthropic, model.client))


@pytest.mark.parametrize('case', [pytest.param(case, id=case.id) for case in CASES])
async def test_durable_unit_request_is_the_whole_historys(allow_model_requests: None, case: Case):
    """The trimmed history makes the request and response the whole history does; guarded histories stay whole."""
    model = _openai_model() if case.provider == 'openai' else _anthropic_model()
    history = case.history()

    durable = model._durable_unit_messages(history, case.settings)  # pyright: ignore[reportPrivateUsage]
    if not case.trims:
        assert durable is history
        return
    # The standing prompt request, then everything from the compaction part on.
    assert [type(message) for message in durable] == [ModelRequest, ModelResponse, ModelRequest]
    assert durable[1].parts[0] == history[3].parts[1]

    whole_response = await model.request(history, case.settings, case.parameters)
    durable_response = await model.request(durable, case.settings, case.parameters)
    whole_request, durable_request = _sent(model)
    assert durable_request == whole_request
    assert durable_response.parts == whole_response.parts
    assert durable_response.provider_details == whole_response.provider_details


def test_trim_is_idempotent_and_keeps_the_standing_prompt():
    """The trimmed history keeps the opening system prompt and latest instructions, and trimming it again changes nothing."""
    model = _anthropic_model()
    history = _history('anthropic')
    durable = model._durable_unit_messages(history, None)  # pyright: ignore[reportPrivateUsage]
    opening = history[0]
    assert isinstance(opening, ModelRequest)
    assert durable[0] == ModelRequest(parts=[opening.parts[0]], instructions='Answer in English.')
    assert model._durable_unit_messages(durable, None) == durable  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize('provider', ['openai', 'anthropic'])
def test_summary_after_the_compaction_part_is_cut_at_first(provider: Provider):
    """A summary written after a provider's compaction part is where the run cuts the history the unit is given.

    The run sends every model the history from the latest summary on, so the provider's part ahead of it is gone
    before the durable unit's input is made, and there's nothing left for `_durable_unit_messages` to cut.
    """
    model = _openai_model() if provider == 'openai' else _anthropic_model()
    history = _history(provider, kept_request=[CompactionPart(content='The log was read.')])
    from_summary = _trim_messages_before_summary(history)
    assert not any(isinstance(part, CompactionPart) for message in from_summary[:-1] for part in message.parts)
    assert model._durable_unit_messages(from_summary, None) is from_summary  # pyright: ignore[reportPrivateUsage]


def test_unfinished_response_before_the_boundary_keeps_the_history():
    model = _anthropic_model()
    history = _history('anthropic')
    history[1] = ModelResponse(parts=[TextPart('Partial')], provider_name='anthropic', state='interrupted')
    assert model._durable_unit_messages(history, None) is history  # pyright: ignore[reportPrivateUsage]


def test_models_that_dont_opt_in_keep_the_history():
    """A model whose adapter hasn't declared what it reads from the history is given all of it."""
    history = _history('anthropic')
    assert TestModel()._durable_unit_messages(history, None) is history  # pyright: ignore[reportPrivateUsage]


def test_wrapper_model_trims_as_its_wrapped_model():
    model = _anthropic_model()
    history = _history('anthropic')
    wrapped = InstrumentedModel(model)
    assert wrapped._durable_unit_messages(history, None) == model._durable_unit_messages(history, None)  # pyright: ignore[reportPrivateUsage]
    assert wrapped._durable_unit_messages(history, None) is not history  # pyright: ignore[reportPrivateUsage]


def test_fallback_model_trims_only_as_every_candidate_would():
    """A candidate that can't send the compaction part needs the history before it, so it's kept (approach from #14012)."""
    history = _history('openai')
    same_provider = FallbackModel(_openai_model(), _openai_model())
    assert same_provider._durable_unit_messages(history, None) == _openai_model()._durable_unit_messages(history, None)  # pyright: ignore[reportPrivateUsage]
    assert same_provider._durable_unit_messages(history, None) is not history  # pyright: ignore[reportPrivateUsage]

    assert FallbackModel(_openai_model(), _anthropic_model())._durable_unit_messages(history, None) is history  # pyright: ignore[reportPrivateUsage]
    assert FallbackModel(_openai_model(), TestModel())._durable_unit_messages(history, None) is history  # pyright: ignore[reportPrivateUsage]
    # A setting the candidates read the whole history for is passed on to them, so the history is kept.
    chained = cast(ModelSettings, {'openai_previous_response_id': 'auto'})
    assert same_provider._durable_unit_messages(history, chained) is history  # pyright: ignore[reportPrivateUsage]
