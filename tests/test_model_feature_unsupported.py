"""A model whose profile can't do what a request asks raises `ModelFeatureUnsupportedError` before sending it.

These are offline tests rather than recorded requests: the check refuses the request before anything is sent, so
there's no request to record, and what they pin is which model the fallback moves to and that the incapable one is never
called. Besides `FunctionModel`, they use an `OpenAIChatModel` on a mock client for a forced `tool_choice`, and real
provider models whose providers point at `LOCAL_BASE_URL`, so a request that got past the check couldn't leave the machine.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import pytest
from inline_snapshot import snapshot
from pydantic import BaseModel

from pydantic_ai import (
    Agent,
    AgentRunResult,
    AudioUrl,
    BinaryContent,
    BinaryImage,
    DocumentUrl,
    FilePart,
    ImageUrl,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    NativeOutput,
    TextPart,
    ToolCallPart,
    ToolOutput,
    ToolReturnPart,
    UploadedFile,
    UserPromptPart,
    VideoUrl,
)
from pydantic_ai.capabilities import ModelFallback, RetryOnModelErrors
from pydantic_ai.exceptions import (
    FallbackExceptionGroup,
    ModelFeature,
    ModelFeatureUnsupportedError,
    ModelRequestRejectedError,
    OutputRetriesExceeded,
    UserError,
)
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.output import OutputSpec
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.settings import ModelSettings

from .conftest import try_import

with try_import() as openai_available:
    from openai.types.chat import ChatCompletionMessage

    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.profiles.openai import OpenAIModelProfile
    from pydantic_ai.providers.openai import OpenAIProvider

    from .models.mock_openai import MockOpenAI, completion_message, get_mock_chat_completion_kwargs

with try_import() as anthropic_available:
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.profiles.anthropic import AnthropicModelProfile
    from pydantic_ai.providers.anthropic import AnthropicProvider

with try_import() as cohere_available:
    from pydantic_ai.models.cohere import CohereModel
    from pydantic_ai.providers.cohere import CohereProvider

with try_import() as mistral_available:
    from pydantic_ai.models.mistral import MistralModel
    from pydantic_ai.providers.mistral import MistralProvider

with try_import() as bedrock_available:
    from pydantic_ai.models.bedrock import BedrockConverseModel
    from pydantic_ai.providers.bedrock import BedrockProvider

needs_openai = pytest.mark.skipif(not openai_available(), reason='openai not installed')
needs_anthropic = pytest.mark.skipif(not anthropic_available(), reason='anthropic not installed')
needs_cohere = pytest.mark.skipif(not cohere_available(), reason='cohere not installed')
needs_mistral = pytest.mark.skipif(not mistral_available(), reason='mistral not installed')
needs_bedrock = pytest.mark.skipif(not bedrock_available(), reason='boto3 not installed')

# The models these tests build send to a mock client or to `LOCAL_BASE_URL`, so none can reach the network.
pytestmark = pytest.mark.usefixtures('allow_model_requests')


class City(BaseModel):
    city: str


def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """What the capable model answers, in whichever output mode the request asks for."""
    params = info.model_request_parameters
    if params.output_tools:
        return ModelResponse(parts=[ToolCallPart(params.output_tools[0].name, {'city': 'Paris'})])
    if params.allow_image_output:
        return ModelResponse(parts=[FilePart(content=BinaryImage(data=b'png', media_type='image/png'))])
    if params.output_object is not None:
        return ModelResponse(parts=[TextPart('{"city": "Paris"}')])
    return ModelResponse(parts=[TextPart('Paris')])


@dataclass
class Incapable:
    """A model that can't serve the case's request, and the requests that reached it."""

    model: Model
    calls: Callable[[], Sequence[object]]


def incapable_function_model(profile: ModelProfile) -> Incapable:
    calls: list[ModelMessage] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # pragma: no cover
        calls.extend(messages)
        return answer(messages, info)

    return Incapable(FunctionModel(respond, model_name='incapable', profile=profile), lambda: calls)


def incapable_forcing_model() -> Incapable:
    mock_client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='unused', role='assistant')))
    model = OpenAIChatModel(
        'incapable',
        provider=OpenAIProvider(openai_client=mock_client),
        profile=OpenAIModelProfile(supports_forced_tool_choice=False),
    )
    return Incapable(model, lambda: get_mock_chat_completion_kwargs(mock_client))


@dataclass
class Case:
    feature: ModelFeature
    output_type: OutputSpec[object]
    incapable: Callable[[], Incapable]
    message: str
    output: object
    capable_profile: ModelProfile | None = None
    model_settings: ModelSettings = field(default_factory=lambda: ModelSettings())
    tools: Sequence[Callable[..., object]] = ()


def capital(country: str) -> str:  # pragma: no cover
    """A function tool that no request in these tests calls."""
    return 'Paris'


CASES = [
    pytest.param(
        Case(
            feature='function_tools',
            output_type=str,
            incapable=lambda: incapable_function_model(ModelProfile(supports_tools=False)),
            tools=[capital],
            message='Tools are not supported by this model.',
            output='Paris',
        ),
        id='function_tools',
    ),
    pytest.param(
        Case(
            feature='native_output',
            output_type=NativeOutput(City),
            incapable=lambda: incapable_function_model(ModelProfile(supports_json_schema_output=False)),
            capable_profile=ModelProfile(supports_json_schema_output=True),
            message='Native structured output is not supported by this model.',
            output=City(city='Paris'),
        ),
        id='native_output',
    ),
    pytest.param(
        Case(
            feature='tool_output',
            output_type=ToolOutput(City),
            incapable=lambda: incapable_function_model(ModelProfile(supports_tools=False)),
            message='Tool output is not supported by this model.',
            output=City(city='Paris'),
        ),
        id='tool_output',
    ),
    pytest.param(
        Case(
            # An `output_type` that doesn't pick a mode resolves to the model's default, here Tool Output.
            feature='tool_output',
            output_type=City,
            incapable=lambda: incapable_function_model(ModelProfile(supports_tools=False)),
            message='Tool output is not supported by this model.',
            output=City(city='Paris'),
        ),
        id='inferred_tool_output',
    ),
    pytest.param(
        Case(
            feature='text_output',
            output_type=str,
            incapable=lambda: incapable_function_model(ModelProfile(supports_text_output=False)),
            message=(
                'Text output is not supported by this model. Give the agent one structured `output_type`, '
                'such as a `BaseModel`, without `str`, `NativeOutput` or `PromptedOutput`.'
            ),
            output='Paris',
        ),
        id='text_output',
    ),
    pytest.param(
        Case(
            feature='image_output',
            output_type=BinaryImage,
            incapable=lambda: incapable_function_model(ModelProfile(supports_image_output=False)),
            capable_profile=ModelProfile(supports_image_output=True),
            message='Image output is not supported by this model.',
            output=BinaryImage(data=b'png', media_type='image/png'),
        ),
        id='image_output',
    ),
    pytest.param(
        Case(
            feature='tool_choice',
            output_type=ToolOutput(City, name='final_result'),
            incapable=incapable_forcing_model,
            model_settings=ModelSettings(tool_choice=['final_result']),
            message=(
                "tool_choice=['final_result'] is not supported by model 'incapable'. "
                "This model does not support forcing tool use. Use `tool_choice='auto'` instead."
            ),
            output=City(city='Paris'),
        ),
        id='tool_choice',
        marks=pytest.mark.skipif(not openai_available(), reason='openai not installed'),
    ),
]


def capable(case: Case) -> FunctionModel:
    return FunctionModel(answer, model_name='capable', profile=case.capable_profile)


@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('chain', ['ModelFallback', 'FallbackModel'])
async def test_fallback_moves_past_a_model_that_cant_serve_the_request(case: Case, chain: str):
    """Both fallbacks move on to the next model without sending the request to the one that can't serve it."""
    incapable = case.incapable()
    if chain == 'ModelFallback':
        agent = Agent(
            incapable.model, output_type=case.output_type, tools=case.tools, capabilities=[ModelFallback(capable(case))]
        )
    else:
        agent = Agent(FallbackModel(incapable.model, capable(case)), output_type=case.output_type, tools=case.tools)

    result = await agent.run('Where?', model_settings=case.model_settings)

    assert result.output == case.output
    assert result.response.model_name == 'capable'
    [attempt] = result.response.failed_attempts or []
    assert (attempt.model_name, attempt.outcome, attempt.error) == (
        'incapable',
        'error',
        f'ModelFeatureUnsupportedError: {case.message}',
    )
    assert incapable.calls() == []


@pytest.mark.parametrize('case', CASES)
async def test_without_a_fallback_the_error_is_raised(case: Case):
    """The error keeps the message it had as a plain `UserError`, and is also a model error naming the feature."""
    incapable = case.incapable()
    agent = Agent(incapable.model, output_type=case.output_type, tools=case.tools)

    with pytest.raises(ModelFeatureUnsupportedError) as exc_info:
        await agent.run('Where?', model_settings=case.model_settings)

    error = exc_info.value
    assert isinstance(error, UserError)
    assert isinstance(error, ModelRequestRejectedError)
    assert str(error) == error.message == case.message
    assert (error.model_name, error.feature) == ('incapable', case.feature)
    assert incapable.calls() == []


@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('chain', ['ModelFallback', 'FallbackModel'])
async def test_a_chain_of_models_that_cant_serve_the_request_raises_their_errors(case: Case, chain: str):
    first, second = case.incapable(), case.incapable()
    if chain == 'ModelFallback':
        agent = Agent(
            first.model, output_type=case.output_type, tools=case.tools, capabilities=[ModelFallback(second.model)]
        )
    else:
        agent = Agent(FallbackModel(first.model, second.model), output_type=case.output_type, tools=case.tools)

    with pytest.raises(FallbackExceptionGroup) as exc_info:
        await agent.run('Where?', model_settings=case.model_settings)

    errors = exc_info.value.exceptions
    assert len(errors) == 2
    assert all(isinstance(error, ModelFeatureUnsupportedError) and error.feature == case.feature for error in errors)
    assert first.calls() == [] and second.calls() == []


class CountingFunctionModel(FunctionModel):
    """A `FunctionModel` that counts the requests made to it, including ones it refuses before calling its function."""

    requests: int = 0

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        self.requests += 1
        return await super().request(messages, model_settings, model_request_parameters)


async def test_retry_on_model_errors_does_not_retry_it():
    """Asking the same model again can't make it support the feature, so `RetryOnModelErrors` raises it at once."""
    model = CountingFunctionModel(answer, model_name='incapable', profile=ModelProfile(supports_tools=False))
    agent = Agent(model, output_type=ToolOutput(City), capabilities=[RetryOnModelErrors(max_attempts=3)])

    with pytest.raises(ModelFeatureUnsupportedError, match=r'^Tool output is not supported by this model\.$'):
        await agent.run('Where?')
    assert model.requests == 1


# --- The probes the agent graph makes with `prepare_request`, which catch the `UserError` it raises ---


class SwitchingProfileModel(FunctionModel):
    """A model that supports Native Output on the run's first request and only Tool Output after it.

    The kept-mode probe sends the second request the first one's Native Output, which the model's check refuses.
    """

    later_requests: bool = False

    @property
    def profile(self) -> ModelProfile:  # pyright: ignore[reportIncompatibleVariableOverride]
        if self.later_requests:
            return ModelProfile(supports_json_schema_output=False, default_structured_output_mode='tool')
        return ModelProfile(supports_json_schema_output=True, default_structured_output_mode='native')


@pytest.mark.moves_cache_prefix(
    reason='the second request sends the output tool the first one, in Native Output, did not'
)
async def test_a_kept_output_mode_the_model_refuses_resolves_again():
    """When the output mode the run kept from its first request is refused, the request resolves its own mode."""
    modes: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        params = info.model_request_parameters
        modes.append(params.output_mode)
        if len(modes) == 1:
            return ModelResponse(parts=[ToolCallPart('switch', {})])
        return answer(messages, info)

    model = SwitchingProfileModel(respond, model_name='switching')
    agent = Agent(model, output_type=City)

    @agent.tool_plain
    def switch() -> str:
        model.later_requests = True
        return 'switched'

    result = await agent.run('Where?')

    assert result.output == City(city='Paris')
    assert modes == ['native', 'tool']


class RefusingOutputToolModel(FunctionModel):
    """A model that uses Tool Output on the run's first request and only Prompted Output after it."""

    later_requests: bool = False

    def prepare_request(
        self, model_settings: ModelSettings | None, model_request_parameters: ModelRequestParameters
    ) -> tuple[ModelSettings | None, ModelRequestParameters]:
        if self.later_requests:
            if model_request_parameters.output_mode == 'tool':
                raise UserError('no output tools')
            model_request_parameters = model_request_parameters.with_default_output_mode('prompted')
        return super().prepare_request(model_settings, model_request_parameters)


@pytest.mark.moves_cache_prefix(reason='the second request changes output mode')
@pytest.mark.parametrize(
    'model_class',
    [
        pytest.param(SwitchingProfileModel, id='kept-native-now-tool'),
        pytest.param(RefusingOutputToolModel, id='kept-tool-now-prompted'),
    ],
)
async def test_output_retries_error_leaves_out_forced_tool_choice_when_the_kept_output_mode_is_refused(
    model_class: type[SwitchingProfileModel] | type[RefusingOutputToolModel],
):
    """When the model refuses the mode the run kept, the request counts as not forced, whatever it resolves to.

    No provider can be made to change its output mode and write tool calls as text on demand, so this isn't a VCR test.
    """
    requests: list[ModelMessage] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        requests.append(messages[-1])
        if len(requests) == 1:
            return ModelResponse(parts=[ToolCallPart('switch', {})])
        return ModelResponse(parts=[TextPart('[{"name": "switch", "parameters": {}}]')])

    model = model_class(respond, model_name='switching')
    agent = Agent(model, output_type=City, retries={'output': 0})

    @agent.tool_plain
    def switch() -> str:
        model.later_requests = True
        return 'switched'

    with pytest.raises(OutputRetriesExceeded) as exc_info:
        await agent.run('Where?')

    assert str(exc_info.value) == snapshot(
        "Exceeded maximum output retries (0). The model wrote tool calls as text, so the host may not parse this model's tool-call format."
    )


# --- A file the model can't take, which the adapter rejects while mapping the request ---


def _answer_after(seen: list[ModelMessage]):
    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.extend(messages)
        return ModelResponse(parts=[TextPart('saw the video')])

    return answer


def _assert_skipped_openai_for_video(result: AgentRunResult[str], seen: list[ModelMessage]):
    assert result.output == 'saw the video'
    # The backup got the `VideoUrl` the first model couldn't take.
    assert any(
        isinstance(part, UserPromptPart)
        and not isinstance(part.content, str)
        and VideoUrl(url=VIDEO_URL) in part.content
        for message in seen
        if isinstance(message, ModelRequest)
        for part in message.parts
    )
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.failed_attempts is not None
    [attempt] = response.failed_attempts
    assert attempt.model_name == 'gpt-4o'
    assert attempt.error is not None
    assert 'VideoUrl is not supported in OpenAI Chat Completions' in attempt.error


def _assert_received(seen: list[ModelMessage], file: UploadedFile):
    assert any(
        isinstance(part, UserPromptPart) and not isinstance(part.content, str) and file in part.content
        for message in seen
        if isinstance(message, ModelRequest)
        for part in message.parts
    )


VIDEO_URL = 'http://localhost/video.mp4'
LOCAL_BASE_URL = 'http://localhost/v1'


def _chat_model() -> OpenAIChatModel:
    # The mapping rejects a `VideoUrl` before any request is made, so this client is never used.
    return OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key='test', base_url=LOCAL_BASE_URL))


@needs_openai
async def test_unsupported_file_raises_feature_error():
    """Not a VCR test: the adapter rejects the `VideoUrl` while mapping, before any request is sent, so there is nothing to record."""
    with pytest.raises(NotImplementedError, match='VideoUrl is not supported in OpenAI Chat Completions') as exc_info:
        await Agent(_chat_model()).run(['Describe', VideoUrl(url=VIDEO_URL)])
    error = exc_info.value
    assert isinstance(error, ModelFeatureUnsupportedError)
    assert isinstance(error, UserError)
    assert (error.model_name, error.feature) == ('gpt-4o', 'video_input')

    # Durable execution engines pickle model errors, so the round trip keeps the class and its fields.
    restored = pickle.loads(pickle.dumps(error))
    assert type(restored) is type(error)
    assert isinstance(restored, NotImplementedError)
    assert (restored.model_name, restored.feature, restored.message) == (
        error.model_name,
        error.feature,
        error.message,
    )


@needs_openai
async def test_fallback_model_moves_past_an_unsupported_file():
    """Not a VCR test: the first model rejects the `VideoUrl` while mapping, before any request is sent, and the backup is a `FunctionModel`."""
    seen: list[ModelMessage] = []
    model = FallbackModel(_chat_model(), FunctionModel(_answer_after(seen), model_name='backup'))
    result = await Agent(model).run(['Describe', VideoUrl(url=VIDEO_URL)])
    _assert_skipped_openai_for_video(result, seen)


@needs_openai
async def test_model_fallback_moves_past_an_unsupported_file():
    """Not a VCR test: the primary model rejects the `VideoUrl` while mapping, before any request is sent, and the backup is a `FunctionModel`."""
    seen: list[ModelMessage] = []
    agent = Agent(_chat_model(), capabilities=[ModelFallback(FunctionModel(_answer_after(seen), model_name='backup'))])
    result = await agent.run(['Describe', VideoUrl(url=VIDEO_URL)])
    _assert_skipped_openai_for_video(result, seen)


@needs_openai
async def test_fallback_model_moves_past_a_chat_model_that_cannot_take_a_document():
    """A Chat model configured without document input rejects the document while mapping, so the chain falls past it.

    Not a VCR test: the first model rejects the document before any request is sent, and the backup is a
    `FunctionModel`.
    """
    seen: list[ModelMessage] = []

    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.extend(messages)
        return ModelResponse(parts=[TextPart('saw the document')])

    document = BinaryContent(b'%PDF-1.4 test', media_type='application/pdf')
    first = OpenAIChatModel(
        'gpt-4o',
        provider=OpenAIProvider(api_key='test', base_url=LOCAL_BASE_URL),
        profile=OpenAIModelProfile(openai_chat_supports_document_input=False),
    )
    model = FallbackModel(first, FunctionModel(answer, model_name='backup'))
    result = await Agent(model).run(['Summarize this document', document])

    assert result.output == 'saw the document'
    assert any(
        isinstance(part, UserPromptPart) and not isinstance(part.content, str) and document in part.content
        for message in seen
        if isinstance(message, ModelRequest)
        for part in message.parts
    )
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.failed_attempts is not None
    [attempt] = response.failed_attempts
    assert attempt.model_name == 'gpt-4o'
    assert attempt.error is not None
    assert 'does not support document input via the Chat Completions API' in attempt.error


@needs_bedrock
async def test_fallback_model_moves_past_a_bedrock_uploaded_file_with_an_unsupported_media_type():
    """Bedrock refuses an `UploadedFile` whose media type has no format while mapping, so the chain falls past it.

    Not a VCR test: the first model rejects the file before any request is sent, and the backup is a `FunctionModel`.
    """
    seen: list[ModelMessage] = []

    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.extend(messages)
        return ModelResponse(parts=[TextPart('saw the file')])

    provider = BedrockProvider(
        region_name='us-east-1', aws_access_key_id='test', aws_secret_access_key='test', base_url=LOCAL_BASE_URL
    )
    first = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=provider)
    model = FallbackModel(first, FunctionModel(answer, model_name='backup'))
    file = UploadedFile(file_id='s3://bucket/file', provider_name='bedrock')
    result = await Agent(model).run(['Analyze this file', file])

    assert result.output == 'saw the file'
    _assert_received(seen, file)
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.failed_attempts is not None
    [attempt] = response.failed_attempts
    assert attempt.model_name == 'us.amazon.nova-pro-v1:0'
    assert attempt.error is not None
    assert 'Unsupported media type for Bedrock UploadedFile' in attempt.error


@needs_bedrock
async def test_fallback_model_moves_past_a_bedrock_uploaded_audio_file():
    """Bedrock takes no audio `UploadedFile` and rejects it while mapping, so the chain falls past it.

    Not a VCR test: the first model rejects the file before any request is sent, and the backup is a `FunctionModel`.
    """
    seen: list[ModelMessage] = []

    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.extend(messages)
        return ModelResponse(parts=[TextPart('saw the file')])

    provider = BedrockProvider(
        region_name='us-east-1', aws_access_key_id='test', aws_secret_access_key='test', base_url=LOCAL_BASE_URL
    )
    first = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=provider)
    model = FallbackModel(first, FunctionModel(answer, model_name='backup'))
    file = UploadedFile(file_id='s3://bucket/clip.mp3', provider_name='bedrock', media_type='audio/mpeg')
    result = await Agent(model).run(['Listen to this file', file])

    assert result.output == 'saw the file'
    _assert_received(seen, file)
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.failed_attempts is not None
    [attempt] = response.failed_attempts
    assert attempt.model_name == 'us.amazon.nova-pro-v1:0'
    assert attempt.error is not None
    assert 'Audio files are not supported for Bedrock UploadedFile' in attempt.error


@needs_openai
async def test_fallback_model_moves_past_a_chat_model_that_cannot_reference_an_uploaded_image():
    """Chat Completions can't reference an uploaded image by `file_id` and rejects it while mapping, so the chain falls past it.

    Not a VCR test: the first model rejects the file before any request is sent, and the backup is a `FunctionModel`.
    """
    seen: list[ModelMessage] = []

    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.extend(messages)
        return ModelResponse(parts=[TextPart('saw the image')])

    model = FallbackModel(_chat_model(), FunctionModel(answer, model_name='backup'))
    file = UploadedFile(file_id='file-123', provider_name='openai', media_type='image/png')
    result = await Agent(model).run(['Describe this image', file])

    assert result.output == 'saw the image'
    _assert_received(seen, file)
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.failed_attempts is not None
    [attempt] = response.failed_attempts
    assert attempt.model_name == 'gpt-4o'
    assert attempt.error is not None
    assert 'Referencing an uploaded image by `file_id` is not supported by OpenAIChatModel' in attempt.error


@needs_anthropic
async def test_fallback_model_moves_past_an_anthropic_uploaded_file_with_an_unsupported_media_type():
    """Anthropic takes no audio `UploadedFile` and rejects it while mapping, so the chain falls past it.

    Not a VCR test: the first model rejects the file before any request is sent, and the backup is a `FunctionModel`.
    """
    seen: list[ModelMessage] = []

    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.extend(messages)
        return ModelResponse(parts=[TextPart('saw the file')])

    first = AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(api_key='test', base_url=LOCAL_BASE_URL))
    model = FallbackModel(first, FunctionModel(answer, model_name='backup'))
    file = UploadedFile(file_id='file-123', provider_name='anthropic', media_type='audio/mpeg')
    result = await Agent(model).run(['Listen to this file', file])

    assert result.output == 'saw the file'
    _assert_received(seen, file)
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.failed_attempts is not None
    [attempt] = response.failed_attempts
    assert attempt.model_name == 'claude-sonnet-4-5'
    assert attempt.error is not None
    assert "Unsupported media type 'audio/mpeg' for Anthropic file upload" in attempt.error


@needs_anthropic
async def test_fallback_model_moves_past_an_anthropic_client_that_cannot_take_a_files_api_file():
    """A client without Files API support (Bedrock, Vertex, Foundry) rejects an Anthropic `UploadedFile` while mapping, so the chain falls past it.

    Not a VCR test: the first model rejects the file before any request is sent, and the backup is a `FunctionModel`.
    """
    seen: list[ModelMessage] = []

    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.extend(messages)
        return ModelResponse(parts=[TextPart('saw the file')])

    first = AnthropicModel(
        'claude-sonnet-4-5',
        provider=AnthropicProvider(api_key='test', base_url=LOCAL_BASE_URL),
        profile=AnthropicModelProfile(anthropic_accepts_file_and_container_ids=False),
    )
    model = FallbackModel(first, FunctionModel(answer, model_name='backup'))
    file = UploadedFile(file_id='file-123', provider_name='anthropic', media_type='image/png')
    result = await Agent(model).run(['Analyze this file', file])

    assert result.output == 'saw the file'
    _assert_received(seen, file)
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.failed_attempts is not None
    [attempt] = response.failed_attempts
    assert attempt.model_name == 'claude-sonnet-4-5'
    assert attempt.error is not None
    assert 'is an Anthropic Files API file, which' in attempt.error


@needs_cohere
@pytest.mark.parametrize(
    'item, feature',
    [
        (ImageUrl(url='http://localhost/a.png'), 'image_input'),
        (AudioUrl(url='http://localhost/a.mp3'), 'audio_input'),
        (VideoUrl(url='http://localhost/a.mp4'), 'video_input'),
        (DocumentUrl(url='http://localhost/a.pdf'), 'document_input'),
        (BinaryContent(b'x', media_type='image/png'), 'image_input'),
        (BinaryContent(b'x', media_type='audio/wav'), 'audio_input'),
        (BinaryContent(b'x', media_type='video/mp4'), 'video_input'),
        (BinaryContent(b'x', media_type='application/pdf'), 'document_input'),
        (UploadedFile(file_id='file-1', provider_name='openai'), 'uploaded_file_input'),
    ],
)
async def test_file_input_feature(
    item: ImageUrl | AudioUrl | VideoUrl | DocumentUrl | BinaryContent | UploadedFile,
    feature: str,
):
    """Cohere takes no files, so each kind of file input reaches its `.feature` through `agent.run`.

    Not a VCR test: Cohere's message mapping refuses the file before any request is built, so there is nothing to record.
    """
    model = CohereModel('command-r7b-12-2024', provider=CohereProvider(api_key='test', base_url=LOCAL_BASE_URL))
    with pytest.raises(ModelFeatureUnsupportedError) as exc_info:
        await Agent(model).run(['Describe', item])
    assert exc_info.value.feature == feature


DOCX = 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'


@needs_anthropic
@pytest.mark.parametrize(
    'item, feature',
    [
        (AudioUrl(url='http://localhost/a.mp3'), 'audio_input'),
        (VideoUrl(url='http://localhost/a.mp4'), 'video_input'),
        (BinaryContent(b'x', media_type='audio/wav'), 'audio_input'),
        (BinaryContent(b'x', media_type=DOCX), 'document_input'),
        (DocumentUrl(url='http://localhost/a.docx', media_type=DOCX), 'document_input'),
        (UploadedFile(file_id='file-1', provider_name='anthropic', media_type='audio/mpeg'), 'uploaded_file_input'),
        (UploadedFile(file_id='file-1', provider_name='anthropic', media_type='video/mp4'), 'uploaded_file_input'),
    ],
)
async def test_anthropic_file_input_feature(
    item: AudioUrl | VideoUrl | DocumentUrl | BinaryContent | UploadedFile,
    feature: str,
):
    """Each kind of file input Anthropic can't take reaches its `.feature` through `agent.run`, before any request.

    Not a VCR test: Anthropic's message mapping refuses the file before any request is built, so there is nothing to
    record.
    """
    model = AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(api_key='test', base_url=LOCAL_BASE_URL))
    with pytest.raises(ModelFeatureUnsupportedError) as exc_info:
        await Agent(model).run(['Describe', item])
    assert exc_info.value.feature == feature


@needs_mistral
async def test_mistral_document_url_file_input_feature():
    """Mistral takes only text-like and PDF documents, so a `.docx` reaches `.feature` through `agent.run`, before any request.

    Not a VCR test: Mistral's message mapping refuses the document before any request is built, so there is nothing to
    record.
    """
    model = MistralModel('mistral-large-latest', provider=MistralProvider(api_key='test', base_url=LOCAL_BASE_URL))
    with pytest.raises(ModelFeatureUnsupportedError) as exc_info:
        await Agent(model).run(['Describe', DocumentUrl(url='https://example.com/report.docx')])
    assert exc_info.value.feature == 'document_input'


@needs_bedrock
async def test_bedrock_tool_return_audio_url_is_a_feature_error():
    """An `AudioUrl` in a tool return raises `ModelFeatureUnsupportedError`, which fallbacks move past.

    Unit test: an agent run's `prepare_messages` swaps tool-return files the profile can't read for a note, but a
    direct `Model.request` doesn't, and it raises before any request is sent, so there is nothing to record.
    """
    provider = BedrockProvider(
        region_name='us-east-1', aws_access_key_id='test', aws_secret_access_key='test', base_url=LOCAL_BASE_URL
    )
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=provider)
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='Play it.')]),
        ModelResponse(parts=[ToolCallPart(tool_name='get_audio', args={}, tool_call_id='tool-1')]),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name='get_audio',
                    tool_call_id='tool-1',
                    content=[AudioUrl(url='https://example.com/clip.mp3')],
                )
            ]
        ),
    ]

    with pytest.raises(NotImplementedError, match='AudioUrl is not supported in Bedrock tool returns') as exc_info:
        await model.request(messages, None, ModelRequestParameters())
    assert isinstance(exc_info.value, ModelFeatureUnsupportedError)
    assert exc_info.value.feature == 'audio_input'
