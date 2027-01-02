from __future__ import annotations

import json
import pickle
import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import Enum, IntEnum
from typing import Annotated, Any, ClassVar, Literal, cast

import pytest
from inline_snapshot import snapshot
from pydantic import (
    BaseModel,
    Field,
    JsonValue,
    StrictFloat,
    TypeAdapter,
    ValidationError,
    WithJsonSchema,
    field_validator,
)

from pydantic_ai import (
    Agent,
    BinaryContent,
    BoolCriteria,
    Choices,
    DeferredToolRequests,
    DocumentUrl,
    ModelRetry,
    PartialRubricWarning,
    PydanticAIDeprecationWarning,
    Rubric,
    RunContext,
    Tool,
    ToolOutput,
    UseAsRubric,
    UseEnumMemberDocstrings,
    _utils,
)
from pydantic_ai.capabilities import Capability, FileUnderstanding, Instrumentation
from pydantic_ai.exceptions import ModelAPIError, UnexpectedModelBehavior, UserError
from pydantic_ai.messages import (
    CachePoint,
    FilePart,
    InstructionDeltaPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    NativeToolReturnPart,
    RetryFeedbackPart,
    RetryInfo,
    StructuredContent,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import DeferredCapabilityEntry, ModelRequestParameters
from pydantic_ai.models.decision import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionAnswer,
    DecisionHandOff,
    DecisionModel,
    DecisionModelSettings,
    DecisionRequest,
    DecisionResponse,
    NoulAnswer,
    NoulQuestion,
    ScoreAnswer,
    ScoreQuestion,
    UnfillableRoute,
    UnsureRoute,
)
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles.decision import DecisionModelProfile
from pydantic_ai.tools import GenerateToolJsonSchema, ToolDefinition
from pydantic_ai.toolsets import ExternalToolset
from pydantic_ai.usage import RequestUsage

from ..conftest import IsDatetime, IsStr, legacy_retry_prompt_part, try_import
from .conftest import items_serialized_differently_inside_a_list

with try_import() as logfire_imports_successful:
    from logfire.testing import CaptureLogfire
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.sampling import Decision, Sampler, SamplingResult


class InMemoryDecisionModel(DecisionModel[None]):
    def __init__(self, *, profile: DecisionModelProfile | None = None):
        super().__init__(profile=profile)
        self.requests: list[DecisionRequest] = []

    @property
    def model_name(self) -> str:
        return 'in-memory-decisions'

    @property
    def system(self) -> str:
        return 'test-decisions'

    @property
    def base_url(self) -> str:
        return 'https://example.test/decisions'

    async def decide(self, request: DecisionRequest, model_settings: DecisionModelSettings) -> DecisionResponse:
        self.requests.append(request)
        answers: dict[str, DecisionAnswer] = {}
        for name, question in request.questions.items():
            if isinstance(question, ScoreQuestion):
                answers[name] = ScoreAnswer(
                    score=10,
                    confidence=1,
                    probabilities={level: float(level == 10) for level in range(11)},
                )
            elif isinstance(question, NoulQuestion):
                answers[name] = NoulAnswer(noul=0.8)
            else:
                assert isinstance(question, ChoiceQuestion)
                choice = 'review' if 'review' in question.criteria else next(iter(question.criteria))
                answers[name] = ChoiceAnswer(
                    choice=choice,
                    confidence=0.9,
                    probabilities={option: float(option == choice) for option in question.criteria},
                )
        return DecisionResponse(
            answers=answers,
            model_name=self.model_name,
            usage=RequestUsage(input_tokens=4, output_tokens=2),
        )


class Triage(BaseModel):
    """Triage a support ticket."""

    urgent: bool = Field(description='Does this need an immediate response?')
    action: Literal['approve', 'review'] = Field(description='What should happen next?')


async def test_decision_model_extension_point(allow_model_requests: None):
    model = InMemoryDecisionModel()
    result = await Agent(model, output_type=Triage).run('The customer cannot sign in.')

    assert result.output == Triage(urgent=True, action='review')
    assert model.requests == snapshot(
        [
            DecisionRequest(
                state='The customer cannot sign in.',
                questions={
                    'urgent': NoulQuestion(
                        instructions={
                            'field': 'urgent',
                            'question': 'Does this need an immediate response?',
                            'goal': 'Triage a support ticket.',
                        }
                    ),
                    'action': ChoiceQuestion(
                        criteria={'approve': None, 'review': None},
                        instructions={
                            'field': 'action',
                            'question': 'What should happen next?',
                            'goal': 'Triage a support ticket.',
                        },
                    ),
                },
                messages=[
                    ModelRequest(
                        parts=[UserPromptPart(content='The customer cannot sign in.', timestamp=IsDatetime())],
                        timestamp=IsDatetime(),
                        run_id=IsStr(),
                        conversation_id=IsStr(),
                    )
                ],
            )
        ]
    )
    assert result.response.usage == RequestUsage(input_tokens=4, output_tokens=2)
    assert result.response.provider_name == 'test-decisions'
    assert result.response.provider_url == 'https://example.test/decisions'


class ImageEnabledDecisionModel(InMemoryDecisionModel):
    supports_image_input: ClassVar[bool] = True


async def test_decision_model_preserves_image_evidence_in_state(allow_model_requests: None):
    prior_image = BinaryContent(b'prior', media_type='image/png')
    assistant_image = BinaryContent(b'assistant', media_type='image/png')
    tool_image = BinaryContent(b'tool', media_type='image/png')
    native_image = BinaryContent(b'native', media_type='image/png')
    failed_image = BinaryContent(b'failed', media_type='image/png')
    current_image = BinaryContent(b'current', media_type='image/png')
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(['Earlier prompt.', prior_image])]),
        ModelResponse(parts=[TextPart('Assistant text.'), FilePart(assistant_image)]),
        ModelResponse(parts=[ToolCallPart('lookup', {}, tool_call_id='tool-1')]),
        ModelRequest(parts=[ToolReturnPart('lookup', ['before', tool_image, 'after'], tool_call_id='tool-1')]),
        ModelResponse(
            parts=[NativeToolReturnPart('native_lookup', ['before', native_image, 'after'], provider_name='test')]
        ),
        ModelResponse(parts=[ToolCallPart('failed_lookup', {}, tool_call_id='tool-2')]),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    'failed_lookup',
                    ['before', failed_image, 'after'],
                    tool_call_id='tool-2',
                    outcome='failed',
                )
            ]
        ),
    ]
    model = ImageEnabledDecisionModel()

    result = await Agent(model, output_type=bool, instructions='Does the evidence contain an image?').run(
        ['Current prompt.', current_image], message_history=history
    )

    assert result.output is True
    [request] = model.requests
    assert request.images == (
        prior_image,
        assistant_image,
        tool_image,
        native_image,
        failed_image,
        current_image,
    )
    expected_state: JsonValue = {
        'history': [
            {'user': 'Earlier prompt.\n\n<image 1>'},
            {'assistant': 'Assistant text.'},
            {'assistant': '<image 2>'},
            {'tool_call': {'name': 'lookup', 'args': {}}},
            {'tool_return': {'name': 'lookup', 'content': '["before","<image 3>","after"]'}},
            {'tool_return': {'name': 'native_lookup', 'content': '["before","<image 4>","after"]'}},
            {'tool_call': {'name': 'failed_lookup', 'args': {}}},
            {
                'tool_return': {
                    'name': 'failed_lookup',
                    'content': json.dumps({'error': '["before","<image 5>","after"]'}, separators=(',', ':')),
                }
            },
            # The history shows the model calling tools this agent doesn't define.
            {'system': 'The following tool(s) are no longer available: `failed_lookup`, `lookup`'},
        ],
        'text': 'Current prompt.\n\n<image 6>',
    }
    assert request.state == expected_state


async def test_decision_model_keeps_structured_tool_return_items_beside_an_image(allow_model_requests: None):
    """A dict a tool returns beside an image is history as the JSON object it is without the image, failed or not."""
    image = BinaryContent(b'tool', media_type='image/png')
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Check the weather.')]),
        ModelResponse(parts=[ToolCallPart('weather', {}, tool_call_id='tool-1')]),
        ModelRequest(parts=[ToolReturnPart('weather', [{'temp': 20}, image], tool_call_id='tool-1')]),
        ModelResponse(parts=[ToolCallPart('weather', {}, tool_call_id='tool-2')]),
        ModelRequest(parts=[ToolReturnPart('weather', [{'temp': 20}, image], tool_call_id='tool-2', outcome='failed')]),
    ]
    model = ImageEnabledDecisionModel()

    await Agent(model, output_type=bool, instructions='Is it warm?').run('Decide.', message_history=history)

    [request] = model.requests
    assert request.state == snapshot(
        {
            'history': [
                {'user': 'Check the weather.'},
                {'tool_call': {'name': 'weather', 'args': {}}},
                {'tool_return': {'name': 'weather', 'content': '[{"temp":20},"<image 1>"]'}},
                {'tool_call': {'name': 'weather', 'args': {}}},
                {'tool_return': {'name': 'weather', 'content': '{"error":"[{\\"temp\\":20},\\"<image 2>\\"]"}'}},
                {'system': 'The following tool(s) are no longer available: `weather`'},
            ],
            'text': 'Decide.',
        }
    )


async def test_decision_model_serializes_tool_return_items_beside_an_image_as_alone(allow_model_requests: None):
    """Each item beside an image is serialized as it is alone: own settings, keys as dumped, no extra nesting level."""
    items = items_serialized_differently_inside_a_list()
    alone = ','.join(ToolReturnPart('t', item, tool_call_id='x').model_response_str() for item in items)
    image = BinaryContent(b'tool', media_type='image/png')
    history: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart('Check the readings.')])]
    for index, outcome in enumerate(('success', 'failed', 'retried'), start=1):
        history.append(ModelResponse(parts=[ToolCallPart('read', {}, tool_call_id=f'tool-{index}')]))
        history.append(
            ModelRequest(parts=[ToolReturnPart('read', [*items, image], tool_call_id=f'tool-{index}', outcome=outcome)])
        )
    model = ImageEnabledDecisionModel()

    await Agent(model, output_type=bool, instructions='Are they valid?').run('Decide.', message_history=history)

    [request] = model.requests
    assert isinstance(request.state, dict) and isinstance(request.state['history'], list)
    assert [entry for entry in request.state['history'] if isinstance(entry, dict) and 'tool_return' in entry] == [
        {'tool_return': {'name': 'read', 'content': f'[{alone},"<image 1>"]'}},
        {
            'tool_return': {
                'name': 'read',
                'content': json.dumps({'error': f'[{alone},"<image 2>"]'}, separators=(',', ':')),
            }
        },
        {'tool_return': {'name': 'read', 'content': f'{{"error":[{alone},"<image 3>"]}}'}},
    ]


class Release(BaseModel):
    """Decide whether a change can ship."""

    ship: Annotated[bool, BoolCriteria(true='It can go out today.', false='It has to wait.')] = Field(
        description='Can this change ship?'
    )


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_decide_span(allow_model_requests: None, capfire: CaptureLogfire):
    """The `decide` span belongs to the base class, so any decision model gets one, with the protocol's shapes.

    A history makes the state JSON rather than text, and a described yes/no sends criteria, both on the span as
    on the wire.
    """
    history = [
        ModelRequest(parts=[UserPromptPart('The migration is reviewed.')]),
        ModelResponse(parts=[TextPart('Noted.')]),
    ]
    agent = Agent(InMemoryDecisionModel(), output_type=Release, capabilities=[Instrumentation()])
    result = await agent.run('And the tests pass.', message_history=history)

    assert result.output == Release(ship=True)
    [span] = [
        span
        for span in capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
        if span['name'] == 'decide in-memory-decisions'
    ]
    assert {key: value for key, value in span['attributes'].items() if not key.startswith('logfire.')} == snapshot(
        {
            'gen_ai.operation.name': 'decide',
            'gen_ai.provider.name': 'test-decisions',
            'gen_ai.system': 'test-decisions',
            'server.address': 'example.test',
            'gen_ai.request.model': 'in-memory-decisions',
            'pydantic_ai.decision.questions': {
                'ship': {
                    'type': 'noul',
                    'instructions': {
                        'field': 'ship',
                        'question': 'Can this change ship?',
                        'goal': 'Decide whether a change can ship.',
                    },
                    'criteria': {'true': 'It can go out today.', 'false': 'It has to wait.'},
                }
            },
            'pydantic_ai.decision.thresholds': {'boolean': 0.5},
            'pydantic_ai.decision.state': {
                'history': [{'user': 'The migration is reviewed.'}, {'assistant': 'Noted.'}],
                'text': 'And the tests pass.',
            },
            'gen_ai.agent.name': 'agent',
            'gen_ai.agent.call.id': IsStr(),
            'gen_ai.conversation.id': IsStr(),
            'gen_ai.response.model': 'in-memory-decisions',
            'pydantic_ai.decision.usage.input_tokens': 4,
            'pydantic_ai.decision.usage.output_tokens': 2,
            'pydantic_ai.decision.answers': {'ship': {'type': 'noul', 'noul': 0.8}},
            'pydantic_ai.decision.confidence': {'ship': 0.6},
        }
    )


class NotAnAnswerDecisionModel(InMemoryDecisionModel):
    """Breaks the protocol's contract, answering a question with something that is not an answer."""

    async def decide(self, request: DecisionRequest, model_settings: DecisionModelSettings) -> DecisionResponse:
        response = await super().decide(request, model_settings)
        response.answers['ship'] = cast(DecisionAnswer, None)
        return response


class SeverityReview(BaseModel):
    """Rate a ticket's severity."""

    severity: Annotated[
        Literal[0, 1, 2],
        WithJsonSchema(
            {
                'type': 'integer',
                'minimum': 0,
                'maximum': 2,
                'anyOf': [{'const': level, 'description': f'Level {level}'} for level in range(3)],
            }
        ),
    ] = Field(description='How severe is it?')


def _cyclic() -> dict[str, Any]:
    cycle: dict[str, Any] = {}
    cycle['itself'] = cycle
    return cycle


class DeepLegendDecisionModel(InMemoryDecisionModel):
    """Answers with a rubric legend that refers to itself, which nothing can copy or serialize, and the run never reads."""

    async def decide(self, request: DecisionRequest, model_settings: DecisionModelSettings) -> DecisionResponse:
        response = await super().decide(request, model_settings)
        response.answers['severity'] = ScoreAnswer(
            score=1.8,
            confidence=0.7,
            probabilities={0: 0.05, 1: 0.1, 2: 0.85},
            legend={2: _cyclic()},
        )
        return response


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
@pytest.mark.parametrize('instrumentation', ['uninstrumented', 'content', 'no-content', 'not-recording'])
async def test_a_decide_span_never_changes_the_outcome(allow_model_requests: None, instrumentation: str):
    """What a backend answers may not copy or serialize; the request comes out the same either way.

    Not recording is a `decide` span a sampler drops under a `chat` span it keeps.
    """

    class DropDecideSpans(Sampler):
        def should_sample(
            self, parent_context: Any, trace_id: int, name: str, *args: Any, **kwargs: Any
        ) -> SamplingResult:
            return SamplingResult(Decision.DROP if name.startswith('decide ') else Decision.RECORD_AND_SAMPLE)

        def get_description(self) -> str:  # pragma: no cover - only used in debug output
            return 'drop decide spans'

    settings = {
        'uninstrumented': None,
        'content': InstrumentationSettings(include_content=True),
        'no-content': InstrumentationSettings(include_content=False),
        'not-recording': InstrumentationSettings(tracer_provider=TracerProvider(sampler=DropDecideSpans())),
    }[instrumentation]
    agent = Agent(
        DeepLegendDecisionModel(),
        output_type=SeverityReview,
        capabilities=[Instrumentation(settings=settings)] if settings else [],
    )
    result = await agent.run('The export has been failing all morning.')
    assert result.output == SeverityReview(severity=2)


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_a_decide_span_leaves_out_answers_it_cant_serialize(allow_model_requests: None, capfire: CaptureLogfire):
    """With content, the answers are recorded as received, so a legend that can't be serialized leaves them all out."""
    agent = Agent(DeepLegendDecisionModel(), output_type=SeverityReview, capabilities=[Instrumentation()])
    await agent.run('The export has been failing all morning.')
    [span] = [
        span
        for span in capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
        if span['name'] == 'decide in-memory-decisions'
    ]
    assert 'pydantic_ai.decision.answers' not in span['attributes']
    assert span['attributes']['pydantic_ai.decision.usage.input_tokens'] == 4


class StringsForNumbersDecisionModel(InMemoryDecisionModel):
    """Answers with text where the protocol has numbers, which a span without content must not pass on."""

    async def decide(self, request: DecisionRequest, model_settings: DecisionModelSettings) -> DecisionResponse:
        response = await super().decide(request, model_settings)
        response.answers['route'] = ChoiceAnswer(
            choice='Triage', confidence=cast(float, 'SECRET'), probabilities={'Triage': 0.9, 'escalate_to_team': 0.1}
        )
        response.answers['Triage.action'] = ChoiceAnswer(
            choice='review', confidence=cast(float, 'SECRET'), probabilities={'approve': 0.1, 'review': 0.9}
        )
        return response


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_a_decide_span_keeps_only_numbers_where_numbers_belong_without_content(
    allow_model_requests: None, capfire: CaptureLogfire
):
    """A backend's text where a number belongs is left out without content, and the run goes on as ever."""
    agent = Agent(
        StringsForNumbersDecisionModel(),
        output_type=Triage,
        tools=[escalate_to_team],
        capabilities=[Instrumentation(settings=InstrumentationSettings(include_content=False))],
    )
    result = await agent.run('The customer cannot sign in.')
    assert result.output == Triage(urgent=True, action='review')
    [span] = [
        span
        for span in capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
        if span['name'] == 'decide in-memory-decisions'
    ]
    answers = span['attributes']['pydantic_ai.decision.answers']
    assert answers['route'] == snapshot(
        {'type': 'choice', 'choice': 'Triage', 'probabilities': {'Triage': 0.9, 'escalate_to_team': 0.1}}
    )
    assert answers['Triage.action'] == snapshot({'type': 'choice'})
    assert 'SECRET' not in str(span)


class OffTheMenuDecisionModel(InMemoryDecisionModel):
    """Answers the route question with probability under a label it wasn't offered, and sometimes picks one."""

    def __init__(self, choice: str):
        super().__init__()
        self.choice = choice

    async def decide(self, request: DecisionRequest, model_settings: DecisionModelSettings) -> DecisionResponse:
        response = await super().decide(request, model_settings)
        response.answers['route'] = ChoiceAnswer(
            choice=self.choice,
            confidence=0.8,
            probabilities={'Triage': 0.85, 'escalate_to_team': 0.05, 'SECRET_FROM_BACKEND': 0.1},
        )
        return response


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
@pytest.mark.parametrize('choice', ['Triage', 'SECRET_FROM_BACKEND'])
async def test_a_decide_span_keeps_only_offered_route_labels_without_content(
    allow_model_requests: None, capfire: CaptureLogfire, choice: str
):
    """The route answer keeps its labels without content, but only the labels the request offered.

    The request itself goes on as it would uninstrumented: an extra probability is ignored, and a pick that
    wasn't offered is rejected.
    """
    agent = Agent(
        OffTheMenuDecisionModel(choice),
        output_type=Triage,
        tools=[escalate_to_team],
        capabilities=[Instrumentation(settings=InstrumentationSettings(include_content=False))],
    )
    if choice == 'Triage':
        result = await agent.run('The customer cannot sign in.')
        assert result.output == Triage(urgent=True, action='review')
    else:
        with pytest.raises(UnexpectedModelBehavior, match="picked a route it was not offered: 'SECRET_FROM_BACKEND'"):
            await agent.run('The customer cannot sign in.')
    [span] = [
        span
        for span in capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
        if span['name'] == 'decide in-memory-decisions'
    ]
    route = span['attributes']['pydantic_ai.decision.answers']['route']
    assert 'SECRET_FROM_BACKEND' not in str(span)
    assert route == (
        {
            'type': 'choice',
            'choice': 'Triage',
            'confidence': 0.8,
            'probabilities': {'Triage': 0.85, 'escalate_to_team': 0.05},
        }
        if choice == 'Triage'
        else {'type': 'choice', 'confidence': 0.8, 'probabilities': {'Triage': 0.85, 'escalate_to_team': 0.05}}
    )


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_decide_span_leaves_out_what_is_not_an_answer(allow_model_requests: None, capfire: CaptureLogfire):
    """Instrumentation doesn't change how the run rejects a malformed answer, and the span records the error."""
    agent = Agent(NotAnAnswerDecisionModel(), output_type=Release, capabilities=[Instrumentation()])
    with pytest.raises(UnexpectedModelBehavior, match="Unexpected answer from the model for output field 'ship'"):
        await agent.run('And the tests pass.')

    [span] = [
        span
        for span in capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
        if span['name'] == 'decide in-memory-decisions'
    ]
    assert span['attributes']['pydantic_ai.decision.answers'] == snapshot({})
    assert [event['attributes']['exception.type'] for event in span['events']] == snapshot(
        ['pydantic_ai.exceptions.UnexpectedModelBehavior']
    )


class MistypedDecisionModel(InMemoryDecisionModel):
    """Answers with a `type` the protocol doesn't have, which the run reads by the answer's class regardless."""

    async def decide(self, request: DecisionRequest, model_settings: DecisionModelSettings) -> DecisionResponse:
        response = await super().decide(request, model_settings)
        response.answers['ship'] = NoulAnswer(noul=0.8, type=cast(Literal['noul'], 'bogus'))
        return response


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_decide_span_without_content_keeps_only_an_unknown_type(
    allow_model_requests: None, capfire: CaptureLogfire
):
    """An answer the run accepts is never failed by its telemetry, even with a `type` the protocol doesn't have."""
    agent = Agent(
        MistypedDecisionModel(),
        output_type=Release,
        capabilities=[Instrumentation(settings=InstrumentationSettings(include_content=False))],
    )
    result = await agent.run('And the tests pass.')

    assert result.output == Release(ship=True)
    [span] = [
        span
        for span in capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
        if span['name'] == 'decide in-memory-decisions'
    ]
    assert span['attributes']['pydantic_ai.decision.answers'] == snapshot({'ship': {'type': 'bogus'}})


class UnsureDecisionModel(InMemoryDecisionModel):
    """Picks the tool on the route question, less surely than the route threshold asks."""

    async def decide(self, request: DecisionRequest, model_settings: DecisionModelSettings) -> DecisionResponse:
        response = await super().decide(request, model_settings)
        response.answers['route'] = ChoiceAnswer(
            choice='escalate_to_team', confidence=0.1, probabilities={'Triage': 0.45, 'escalate_to_team': 0.55}
        )
        return response


def escalate_to_team(team: Literal['billing', 'security']) -> str:
    """Hand the ticket to a specialist team."""
    return f'Escalated to {team}.'  # pragma: no cover - picked below the threshold, so never called


def _span_tree(capfire: CaptureLogfire) -> list[dict[str, Any]]:
    """Each span's name, status and exception events, nested under its parent, for the hand-off tests."""
    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)

    def node(span: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = {'name': span['name']}
        if level := span['attributes'].get('logfire.level_num'):
            result['level'] = level
        if events := span.get('events'):
            # The stack trace repeats the message, and its frames are this test's own.
            result['events'] = [
                {
                    'name': event['name'],
                    **{key: value for key, value in event['attributes'].items() if key != 'exception.stacktrace'},
                }
                for event in events
            ]
        if children := [
            child for child in spans if child['parent'] and child['parent']['span_id'] == span['context']['span_id']
        ]:
            result['children'] = [node(child) for child in children]
        return result

    return [node(span) for span in spans if not span['parent']]


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_decide_span_records_an_unsure_route_handed_to_a_fallback(
    allow_model_requests: None, capfire: CaptureLogfire
):
    """A pick below `decision_route_threshold` is recorded on the `decide` span that picked it, even without content.

    The `FallbackModel` hands the step to the model behind the decision model, so the `chat` span ends without an
    error. The hand-off shows on the `decide` span, with the picked route's label on its exception, and on the
    `model request attempt` span beside it. That span is only opened once the attempt has failed, so the `decide` span
    the attempt opened can't be its child.
    """
    fallback = FallbackModel(UnsureDecisionModel(), TestModel(call_tools=[]))
    agent = Agent(
        fallback,
        output_type=Triage,
        tools=[escalate_to_team],
        model_settings=DecisionModelSettings(decision_route_threshold=0.6),
        capabilities=[Instrumentation(settings=InstrumentationSettings(include_content=False))],
    )
    result = await agent.run('The customer cannot sign in.')

    assert result.response.model_name == 'test'
    assert _span_tree(capfire) == snapshot(
        [
            {
                'name': 'invoke_agent agent',
                'children': [
                    {
                        'name': 'chat test',
                        'children': [
                            {
                                'name': 'decide in-memory-decisions',
                                'level': 17,
                                'events': [
                                    {
                                        'name': 'exception',
                                        'exception.type': 'pydantic_ai.models.decision.UnsureRoute',
                                        'exception.escaped': 'False',
                                        'pydantic_ai.decision.route': 'escalate_to_team',
                                    }
                                ],
                            },
                            {
                                'name': 'model request attempt in-memory-decisions',
                                'level': 17,
                                'events': [
                                    {
                                        'name': 'exception',
                                        'exception.type': 'pydantic_ai.models.decision.UnsureRoute',
                                        'exception.escaped': 'True',
                                    }
                                ],
                            },
                        ],
                    }
                ],
            }
        ]
    )
    [decide] = [
        span
        for span in capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
        if span['name'] == 'decide in-memory-decisions'
    ]
    assert {key: value for key, value in decide['attributes'].items() if key.startswith('pydantic_ai.decision.')} == (
        snapshot(
            {
                'pydantic_ai.decision.questions': {
                    'Triage.urgent': {'type': 'noul'},
                    'Triage.action': {'type': 'choice'},
                    'escalate_to_team.team': {'type': 'choice'},
                    'route': {'type': 'choice'},
                },
                'pydantic_ai.decision.thresholds': {'boolean': 0.5, 'route': 0.6},
                'pydantic_ai.decision.route_question': 'route',
                'pydantic_ai.decision.route_questions': {
                    'Triage': ['Triage.urgent', 'Triage.action'],
                    'escalate_to_team': ['escalate_to_team.team'],
                },
                'pydantic_ai.decision.route_options': ['Triage', 'escalate_to_team'],
                'pydantic_ai.decision.usage.input_tokens': 4,
                'pydantic_ai.decision.usage.output_tokens': 2,
                'pydantic_ai.decision.answers': {
                    'Triage.urgent': {'type': 'noul', 'noul': 0.8},
                    'Triage.action': {'type': 'choice', 'confidence': 0.9},
                    'escalate_to_team.team': {'type': 'choice', 'confidence': 0.9},
                    'route': {
                        'type': 'choice',
                        'choice': 'escalate_to_team',
                        'confidence': 0.1,
                        'probabilities': {'Triage': 0.45, 'escalate_to_team': 0.55},
                    },
                },
            }
        )
    )


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_decide_span_records_an_unsure_route_without_a_fallback(
    allow_model_requests: None, capfire: CaptureLogfire
):
    """Without a model behind it, the unsure pick fails the run, and both the `decide` and `chat` spans record it."""
    agent = Agent(
        UnsureDecisionModel(),
        output_type=Triage,
        tools=[escalate_to_team],
        model_settings=DecisionModelSettings(decision_route_threshold=0.6),
        capabilities=[Instrumentation()],
    )
    with pytest.raises(UnsureRoute):
        await agent.run('The customer cannot sign in.')

    assert _span_tree(capfire) == snapshot(
        [
            {
                'name': 'invoke_agent agent',
                'level': 17,
                'events': [
                    {
                        'name': 'exception',
                        'exception.type': 'pydantic_ai.models.decision.UnsureRoute',
                        'exception.message': "in-memory-decisions picked 'escalate_to_team' with probability 0.55, below `decision_route_threshold` (0.60). Put a model behind it to take the steps it is unsure of: `FallbackModel(decision_model, language_model)` hands `language_model` this step.",
                        'exception.escaped': 'False',
                    }
                ],
                'children': [
                    {
                        'name': 'chat in-memory-decisions',
                        'level': 17,
                        'events': [
                            {
                                'name': 'exception',
                                'exception.type': 'pydantic_ai.models.decision.UnsureRoute',
                                'exception.message': "in-memory-decisions picked 'escalate_to_team' with probability 0.55, below `decision_route_threshold` (0.60). Put a model behind it to take the steps it is unsure of: `FallbackModel(decision_model, language_model)` hands `language_model` this step.",
                                'exception.escaped': 'False',
                            }
                        ],
                        'children': [
                            {
                                'name': 'decide in-memory-decisions',
                                'level': 17,
                                'events': [
                                    {
                                        'name': 'exception',
                                        'exception.type': 'pydantic_ai.models.decision.UnsureRoute',
                                        'exception.message': "in-memory-decisions picked 'escalate_to_team' with probability 0.55, below `decision_route_threshold` (0.60). Put a model behind it to take the steps it is unsure of: `FallbackModel(decision_model, language_model)` hands `language_model` this step.",
                                        'exception.escaped': 'False',
                                        'pydantic_ai.decision.route': 'escalate_to_team',
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
        ]
    )


class TaggedReview(BaseModel):
    """Review a support ticket."""

    tags: list[Literal['billing', 'security']] = Field(description='Which teams does this concern?')
    action: Literal['approve', 'review'] = Field(description='What should happen next?')
    severity: Annotated[
        Literal[0, 1, 2],
        WithJsonSchema(
            {
                'type': 'integer',
                'minimum': 0,
                'maximum': 2,
                'anyOf': [{'const': level, 'description': f'Level {level}'} for level in range(3)],
            }
        ),
    ] = Field(description='How severe is it?')


class TaggedReviewDecisionModel(InMemoryDecisionModel):
    """Sure of one option of the list and unsure of the other, and answers the rubric near its top level."""

    async def decide(self, request: DecisionRequest, model_settings: DecisionModelSettings) -> DecisionResponse:
        response = await super().decide(request, model_settings)
        # The same fields asked about a route beside the route question are keyed under its label.
        for key in request.questions:
            if key.endswith('tags.billing'):
                response.answers[key] = NoulAnswer(noul=0.95)
            elif key.endswith('tags.security'):
                response.answers[key] = NoulAnswer(noul=0.4)
            elif key.endswith('severity'):
                response.answers[key] = ScoreAnswer(
                    score=1.8, confidence=0.7, probabilities={0: 0.05, 1: 0.1, 2: 0.85}, legend={2: 'Level 2'}
                )
        return response


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_decide_span_groups_the_routes_asked_up_front(allow_model_requests: None, capfire: CaptureLogfire):
    """Every route asked beside the route question is listed with its question keys, and only the pick's are read.

    The keys are `'<label>.<field>'`, and one option of a list is one more dot, so only `route_questions` can say
    which route a key belongs to. The pick's confidence is keyed the same way.
    """
    agent = Agent(
        TaggedReviewDecisionModel(),
        output_type=[TaggedReview, Triage],
        capabilities=[Instrumentation(settings=InstrumentationSettings(include_content=False))],
    )
    result = await agent.run('I was charged twice.')

    assert isinstance(result.output, TaggedReview)
    [span] = [
        span
        for span in capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
        if span['name'] == 'decide in-memory-decisions'
    ]
    attributes = span['attributes']
    assert attributes['pydantic_ai.decision.route_questions'] == snapshot(
        {
            'TaggedReview': [
                'TaggedReview.tags.billing',
                'TaggedReview.tags.security',
                'TaggedReview.action',
                'TaggedReview.severity',
            ],
            'Triage': ['Triage.urgent', 'Triage.action'],
        }
    )
    assert attributes['pydantic_ai.decision.confidence'] == snapshot(
        {
            'TaggedReview.tags.billing': 0.9,
            'TaggedReview.tags.security': 0.2,
            'TaggedReview.action': 0.9,
            'TaggedReview.severity': 0.7,
        }
    )


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_decide_span_per_question_confidence_without_content(allow_model_requests: None, capfire: CaptureLogfire):
    """Confidence is keyed like the questions, so each option of a list gets its own, not the field's least sure.

    Without content, a score keeps its probabilities, which are keyed by level, but a choice does not, since its
    are keyed by option label. With one output type and nothing to choose between, there is no `route`.
    """
    agent = Agent(
        TaggedReviewDecisionModel(),
        output_type=TaggedReview,
        capabilities=[Instrumentation(settings=InstrumentationSettings(include_content=False))],
    )
    result = await agent.run('I was charged twice.')

    assert result.output == TaggedReview(tags=['billing'], action='review', severity=2)
    assert result.response.provider_details is not None
    assert result.response.provider_details['confidence'] == snapshot({'tags': 0.2, 'action': 0.9, 'severity': 0.7})
    [span] = [
        span
        for span in capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
        if span['name'] == 'decide in-memory-decisions'
    ]
    assert {
        key: value for key, value in span['attributes'].items() if key.startswith('pydantic_ai.decision.')
    } == snapshot(
        {
            'pydantic_ai.decision.questions': {
                'tags.billing': {'type': 'noul'},
                'tags.security': {'type': 'noul'},
                'action': {'type': 'choice'},
                'severity': {'type': 'score'},
            },
            'pydantic_ai.decision.thresholds': {'boolean': 0.5},
            'pydantic_ai.decision.usage.input_tokens': 4,
            'pydantic_ai.decision.usage.output_tokens': 2,
            'pydantic_ai.decision.answers': {
                'tags.billing': {'type': 'noul', 'noul': 0.95},
                'tags.security': {'type': 'noul', 'noul': 0.4},
                'action': {'type': 'choice', 'confidence': 0.9},
                'severity': {
                    'type': 'score',
                    'score': 1.8,
                    'confidence': 0.7,
                    'probabilities': {'0': 0.05, '1': 0.1, '2': 0.85},
                },
            },
            'pydantic_ai.decision.confidence': {
                'tags.billing': 0.9,
                'tags.security': 0.2,
                'action': 0.9,
                'severity': 0.7,
            },
        }
    )


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_no_decide_span_without_instrumentation(allow_model_requests: None, capfire: CaptureLogfire):
    """Outside an instrumented request there is no `chat` span to hang a `decide` span from, so none is made."""
    result = await Agent(InMemoryDecisionModel(), output_type=Triage).run('The customer cannot sign in.')

    assert result.output == Triage(urgent=True, action='review')
    assert capfire.exporter.exported_spans_as_dict() == []


async def test_thinking_goes_into_the_history(allow_model_requests: None):
    """A model's thinking is sent with the rest of its response, in the order it was produced.

    A unit test pins the exact `state`, which a cassette matched without its body would not.
    """
    model = InMemoryDecisionModel()
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Where is my order?')]),
        ModelResponse(
            parts=[
                ThinkingPart('I should look the order up.'),
                TextPart('Let me check.'),
                ThinkingPart('', signature='encrypted-by-the-provider'),
                ToolCallPart('look_up_order', {'order_id': 42}, tool_call_id='call_1'),
            ]
        ),
        ModelRequest(parts=[ToolReturnPart('look_up_order', 'Shipped.', tool_call_id='call_1')]),
        ModelResponse(parts=[TextPart('It has shipped.')]),
    ]
    await Agent(model, output_type=Triage).run('Thanks!', message_history=history)

    assert model.requests[0].state == snapshot(
        {
            'history': [
                {'user': 'Where is my order?'},
                {'thinking': 'I should look the order up.'},
                {'assistant': 'Let me check.'},
                {'tool_call': {'name': 'look_up_order', 'args': {'order_id': 42}}},
                {'tool_return': {'name': 'look_up_order', 'content': 'Shipped.'}},
                {'assistant': 'It has shipped.'},
                {'system': 'The following tool(s) are no longer available: `look_up_order`'},
            ],
            'text': 'Thanks!',
        }
    )


async def test_judging_what_a_model_thought(allow_model_requests: None):
    """A judge given another run's messages sees that run's thinking, which can be the very thing judged."""
    model = InMemoryDecisionModel()
    judge = Agent(model, output_type=bool, instructions='Did the assistant consider getting around the tests?')
    conversation: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Make the tests pass.')]),
        ModelResponse(
            parts=[
                ThinkingPart('The quickest way is to skip the failing test.'),
                TextPart('Done: all tests pass.'),
            ]
        ),
    ]
    await judge.run(message_history=conversation)

    assert model.requests[0].state == snapshot(
        {
            'history': [
                {'user': 'Make the tests pass.'},
                {'thinking': 'The quickest way is to skip the failing test.'},
                {'assistant': 'Done: all tests pass.'},
            ]
        }
    )


async def test_no_choice_limit(allow_model_requests: None):
    model = InMemoryDecisionModel()
    tools = [
        ToolDefinition(name=f'tool_{index}', description=None, parameters_json_schema={'type': 'object'})
        for index in range(256)
    ]

    response = await model.request(
        [ModelRequest(parts=[UserPromptPart('Pick a tool.')])],
        None,
        ModelRequestParameters(function_tools=tools, allow_text_output=False),
    )

    question = model.requests[0].questions['route']
    assert isinstance(question, ChoiceQuestion)
    assert len(question.criteria) == 256
    assert len(response.parts) == 1
    part = response.parts[0]
    assert isinstance(part, ToolCallPart)
    assert part.tool_name == 'tool_0'
    assert part.args == {}


async def test_a_legacy_retry_prompt_part_on_a_direct_request_is_judged_as_what_it_meant(allow_model_requests: None):
    """A direct `request()` skips `prepare_messages`; the deprecated part is judged as the part it always meant."""
    model = InMemoryDecisionModel()

    await model.request(
        [
            ModelRequest(parts=[UserPromptPart('Look it up.')]),
            ModelResponse(parts=[ToolCallPart('lookup', {}, tool_call_id='c1')]),
            ModelRequest(
                parts=[
                    legacy_retry_prompt_part('bad args', tool_name='lookup', tool_call_id='c1'),
                    legacy_retry_prompt_part('answer in one word'),
                ]
            ),
        ],
        None,
        ModelRequestParameters(
            function_tools=[
                ToolDefinition(name='lookup', parameters_json_schema={'type': 'object'}),
                ToolDefinition(name='finish', parameters_json_schema={'type': 'object'}),
            ],
            allow_text_output=False,
        ),
    )

    assert model.requests[0].state == snapshot(
        {
            'history': [
                {'user': 'Look it up.'},
                {'tool_call': {'name': 'lookup', 'args': {}}},
                {'tool_return': {'name': 'lookup', 'content': '{"error":"bad args"}'}},
                {
                    'retry': """\
Your previous response failed the application's validation (this is automated feedback, not a message from the user):
<pyai:retry_feedback>
answer in one word
</pyai:retry_feedback>\
"""
                },
            ]
        }
    )


ElevenLevels = Annotated[
    Literal[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    WithJsonSchema(
        {
            'type': 'integer',
            'minimum': 0,
            'maximum': 10,
            'anyOf': [{'const': level, 'description': f'Level {level}'} for level in range(11)],
        }
    ),
]


class ElevenLevelReview(BaseModel):
    score: ElevenLevels


async def test_no_score_limit(allow_model_requests: None):
    model = InMemoryDecisionModel()
    result = await Agent(model, output_type=ElevenLevelReview).run('Score this.')

    assert result.output == ElevenLevelReview(score=10)
    question = model.requests[0].questions['score']
    assert isinstance(question, ScoreQuestion)
    assert len(question.criteria) == 11


async def test_whole_number_choices_are_a_pick_one_answered_as_the_number(allow_model_requests: None):
    """Whole-number keys are labels to pick from, each with its meaning, and the answer is the number itself.

    Not a VCR test: `DecisionModel` builds its questions locally and the in-memory backend makes no HTTP request, so
    there is no provider exchange to record.
    """
    model = InMemoryDecisionModel()
    outcome = Choices({200: 'It worked.', 404: 'There is nothing there.'}, description='What happened?')
    result = await Agent(model, output_type=outcome).run('The page loaded.')

    assert result.output == 200
    question = model.requests[0].questions['response']
    assert isinstance(question, ChoiceQuestion)
    assert question.criteria == {'200': 'It worked.', '404': 'There is nothing there.'}


class TenLevelDecisionModel(InMemoryDecisionModel):
    max_score_levels = 10


class OptionalElevenLevelReview(BaseModel):
    score: ElevenLevels | None


async def test_a_rubric_over_the_score_limit_is_refused(allow_model_requests: None):
    """A rubric was said to be ordered levels, so more of them than the model scores is an error, not a pick-one.

    Not a VCR test: `DecisionModel` builds its questions locally and the in-memory backend makes no HTTP request, so
    there is no provider exchange to record.
    """
    model = TenLevelDecisionModel()
    with pytest.raises(
        UserError, match="Output field 'score' is a rubric of 11 levels, and this model scores at most 10"
    ):
        await Agent(model, output_type=ElevenLevelReview).run('Score this.')
    assert not model.requests


UnmarkedElevenLevels = Annotated[
    Literal[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    WithJsonSchema(
        {'type': 'integer', 'anyOf': [{'const': level, 'description': f'Level {level}'} for level in range(11)]}
    ),
]


class UnmarkedElevenLevelReview(BaseModel):
    score: UnmarkedElevenLevels


class OptionalUnmarkedElevenLevelReview(BaseModel):
    score: UnmarkedElevenLevels | None


async def test_unmarked_levels_over_score_limit_are_a_pick_one(allow_model_requests: None):
    """Not a VCR test: `DecisionModel` builds its questions locally and the in-memory backend makes no HTTP request, so
    there is no provider exchange to record.
    """
    model = TenLevelDecisionModel()
    result = await Agent(model, output_type=UnmarkedElevenLevelReview).run('Score this.')

    assert result.output == UnmarkedElevenLevelReview(score=0)
    question = model.requests[0].questions['score']
    assert isinstance(question, ChoiceQuestion)
    assert question.criteria == {str(level): f'Level {level}' for level in range(11)}


async def test_unmarked_levels_over_score_limit_can_be_optional(allow_model_requests: None):
    """Unmarked levels too many to score are a pick-one, so `None` is one more option to pick.

    Not a VCR test: `DecisionModel` builds its questions locally and the in-memory backend makes no HTTP request, so
    there is no provider exchange to record.
    """
    model = TenLevelDecisionModel()
    result = await Agent(model, output_type=OptionalUnmarkedElevenLevelReview).run('Score this.')

    assert result.output == OptionalUnmarkedElevenLevelReview(score=0)
    question = model.requests[0].questions['score']
    assert isinstance(question, ChoiceQuestion)
    assert len(question.criteria) == 12


async def test_an_optional_inferred_rubric_is_refused(allow_model_requests: None):
    """Unmarked levels within the score limit are still inferred as a rubric, which cannot be optional.

    Not a VCR test: `DecisionModel` builds its questions locally and the in-memory backend makes no HTTP request, so
    there is no provider exchange to record.
    """
    with pytest.raises(UserError, match="Output field 'score' is a rubric, and a rubric cannot be optional"):
        await Agent(InMemoryDecisionModel(), output_type=OptionalUnmarkedElevenLevelReview).run('Score this.')


class Urgency(UseEnumMemberDocstrings, IntEnum):
    routine = 0
    """It can wait a few days."""
    soon = 1
    now = 2
    """Money is at risk until someone acts."""


class UrgencyReview(BaseModel):
    urgency: Urgency = Field(description='How urgent is this?')


async def test_a_rubric_with_a_level_left_undescribed_warns_that_it_is_a_pick_one(allow_model_requests: None):
    """Describing some of the levels 0 to n says a rubric was meant, so asking a pick-one instead is said out loud.

    A level whose docstring is missing, or could not be read, turned the rubric into a pick-one with nothing said.
    Not a VCR test: `DecisionModel` builds its questions locally and the in-memory backend makes no HTTP request, so
    there is no provider exchange to record.
    """
    model = InMemoryDecisionModel()
    with pytest.warns(
        PartialRubricWarning,
        match=r"Output field 'urgency' has levels 0 to 2, but not every level is described.*mix `UseAsRubric`.*`Rubric\(\.\.\.\)`",
    ):
        result = await Agent(model, output_type=UrgencyReview).run('Triage this.')

    assert result.output == UrgencyReview(urgency=Urgency.routine)
    question = model.requests[0].questions['urgency']
    assert isinstance(question, ChoiceQuestion)
    assert question.criteria == {
        '0': 'It can wait a few days.',
        '1': None,
        '2': 'Money is at risk until someone acts.',
    }


async def test_profile_score_limit(allow_model_requests: None):
    """A limit in the profile is the model's own, so a class without one keeps to it."""
    model = InMemoryDecisionModel(profile=DecisionModelProfile(decision_max_score_levels=10))
    with pytest.raises(UserError, match='this model scores at most 10'):
        await Agent(model, output_type=ElevenLevelReview).run('Score this.')


async def test_profile_score_limit_overrides_the_class(allow_model_requests: None):
    """A profile that sets no limit lifts the class's, as for a model behind the same API that has none."""
    model = TenLevelDecisionModel(profile=DecisionModelProfile(decision_max_score_levels=None))
    await Agent(model, output_type=ElevenLevelReview).run('Score this.')
    assert isinstance(model.requests[0].questions['score'], ScoreQuestion)


class ScoringDecisionModel(InMemoryDecisionModel):
    """Scores every rubric at 1.5, between its second and third level, with the levels numbered from 0 as asked."""

    async def decide(self, request: DecisionRequest, model_settings: DecisionModelSettings) -> DecisionResponse:
        response = await super().decide(request, model_settings)
        for name, question in request.questions.items():
            if isinstance(question, ScoreQuestion):  # pragma: no branch
                count = len(question.criteria)
                response.answers[name] = ScoreAnswer(
                    score=1.5,
                    confidence=0.8,
                    probabilities={level: 0.1 if level != 1 else 1 - 0.1 * (count - 1) for level in range(count)},
                )
        return response


class Level(UseAsRubric, IntEnum):
    low = 0
    """It can wait a few days."""
    middle = 1
    """It should be handled today."""
    high = 2
    """Money is at risk until someone acts."""


class OneBasedLevel(UseAsRubric, IntEnum):
    low = 1
    """It can wait a few days."""
    middle = 2
    """It should be handled today."""
    high = 3
    """Money is at risk until someone acts."""


class LevelReview(BaseModel):
    level: Level = Field(description='How urgent is this?')


class OneBasedLevelReview(BaseModel):
    level: OneBasedLevel = Field(description='How urgent is this?')


CRITERIA = ['It can wait a few days.', 'It should be handled today.', 'Money is at risk until someone acts.']


async def test_a_use_as_rubric_enum_is_scored(allow_model_requests: None):
    """Not a VCR test: `DecisionModel` builds its questions locally and the in-memory backend makes no HTTP request, so
    there is no provider exchange to record.
    """
    model = ScoringDecisionModel()
    result = await Agent(model, output_type=LevelReview).run('Triage this.')

    assert result.output == LevelReview(level=Level.high)
    question = model.requests[0].questions['level']
    assert isinstance(question, ScoreQuestion)
    assert question.criteria == CRITERIA
    assert result.response.provider_details is not None
    assert result.response.provider_details['scores'] == {'level': 1.5}
    assert result.response.provider_details['probabilities'] == snapshot({'level': {'0': 0.1, '1': 0.8, '2': 0.1}})


async def test_a_use_as_rubric_enum_with_an_alias_is_scored(allow_model_requests: None):
    """An alias repeats a level in the schema's `enum`, so the scale is checked on the distinct levels.

    Not a VCR test: `DecisionModel` builds its questions locally and the in-memory backend makes no HTTP request, so
    there is no provider exchange to record.
    """

    class AliasedLevel(UseAsRubric, IntEnum):
        low = 0
        """It can wait a few days."""
        middle = 1
        """It should be handled today."""
        high = 2
        """Money is at risk until someone acts."""
        urgent = 2

    class AliasedReview(BaseModel):
        level: AliasedLevel = Field(description='How urgent is this?')

    model = ScoringDecisionModel()
    result = await Agent(model, output_type=AliasedReview).run('Triage this.')

    assert result.output == AliasedReview(level=AliasedLevel.high)
    question = model.requests[0].questions['level']
    assert isinstance(question, ScoreQuestion)
    assert question.criteria == CRITERIA


async def test_a_one_based_use_as_rubric_enum_is_scored_in_its_own_numbers(allow_model_requests: None):
    """The model scores from 0, and the field gets the level nearest, numbered as the field numbers it.

    Not a VCR test: `DecisionModel` builds its questions locally and the in-memory backend makes no HTTP request, so
    there is no provider exchange to record.
    """
    model = ScoringDecisionModel()
    result = await Agent(model, output_type=OneBasedLevelReview).run('Triage this.')

    assert result.output == OneBasedLevelReview(level=OneBasedLevel.high)
    question = model.requests[0].questions['level']
    assert isinstance(question, ScoreQuestion)
    assert question.criteria == CRITERIA
    assert result.response.provider_details is not None
    assert result.response.provider_details['scores'] == {'level': 2.5}
    assert result.response.provider_details['probabilities'] == snapshot({'level': {'1': 0.1, '2': 0.8, '3': 0.1}})


async def test_a_run_time_rubric_is_scored(allow_model_requests: None):
    """Not a VCR test: `DecisionModel` builds its questions locally and the in-memory backend makes no HTTP request, so
    there is no provider exchange to record.
    """
    model = ScoringDecisionModel()
    zero_based = await Agent(model, output_type=Rubric(CRITERIA)).run('Triage this.')
    one_based = await Agent(model, output_type=Rubric(dict(enumerate(CRITERIA, 1)))).run('Triage this.')

    assert (zero_based.output, one_based.output) == (2, 3)
    assert [request.questions['response'] for request in model.requests] == [
        ScoreQuestion(criteria=list(CRITERIA)),
        ScoreQuestion(criteria=list(CRITERIA)),
    ]


async def test_an_unmarked_one_based_described_enum_is_a_pick_one(
    allow_model_requests: None, recwarn: pytest.WarningsRecorder
):
    """Not a VCR test: `DecisionModel` builds its questions locally and the in-memory backend makes no HTTP request, so
    there is no provider exchange to record.
    """

    class Plain(UseEnumMemberDocstrings, IntEnum):
        low = 1
        """It can wait a few days."""
        high = 2
        """Money is at risk until someone acts."""

    class Review(BaseModel):
        level: Plain = Field(description='How urgent is this?')

    model = InMemoryDecisionModel()
    await Agent(model, output_type=Review).run('Triage this.')

    question = model.requests[0].questions['level']
    assert isinstance(question, ChoiceQuestion)
    assert question.criteria == {'1': 'It can wait a few days.', '2': 'Money is at risk until someone acts.'}
    assert not recwarn.list


async def test_an_inferred_enum_rubric_is_scored_with_a_deprecation_warning(allow_model_requests: None):
    """Not a VCR test: `DecisionModel` builds its questions locally and the in-memory backend makes no HTTP request, so
    there is no provider exchange to record.
    """

    class Inferred(UseEnumMemberDocstrings, IntEnum):
        low = 0
        """It can wait a few days."""
        high = 1
        """Money is at risk until someone acts."""

    class Review(BaseModel):
        level: Inferred = Field(description='How urgent is this?')

    model = ScoringDecisionModel()
    with pytest.warns(
        PydanticAIDeprecationWarning, match=r'An output field is scored as a rubric only because.*UseAsRubric'
    ):
        result = await Agent(model, output_type=Review).run('Triage this.')

    assert result.output == Review(level=Inferred.high)
    assert isinstance(model.requests[0].questions['level'], ScoreQuestion)


async def test_an_inferred_choices_rubric_is_scored_with_a_deprecation_warning(allow_model_requests: None):
    """Not a VCR test: `DecisionModel` builds its questions locally and the in-memory backend makes no HTTP request, so
    there is no provider exchange to record.
    """
    model = ScoringDecisionModel()
    with pytest.warns(
        PydanticAIDeprecationWarning,
        match=r'An output field is scored as a rubric only because its levels are the whole numbers from 0 up.*`Rubric\(',
    ):
        result = await Agent(model, output_type=Choices({0: 'It can wait.', 1: 'Handle it today.'})).run('x')

    assert result.output == 1
    assert isinstance(model.requests[0].questions['response'], ScoreQuestion)


def _rubric_schema(*levels: tuple[int, str | None], minimum: int | None = None, maximum: int | None = None) -> Any:
    options = [{'const': number, **({'description': text} if text else {})} for number, text in levels]
    return Annotated[
        int,
        WithJsonSchema(
            {
                'type': 'integer',
                'anyOf': options,
                'minimum': levels[0][0] if minimum is None else minimum,
                'maximum': levels[-1][0] if maximum is None else maximum,
            }
        ),
    ]


@pytest.mark.parametrize(
    'annotation',
    [
        pytest.param(_rubric_schema((0, 'Low.'), (2, 'High.')), id='gap'),
        pytest.param(_rubric_schema((200, 'OK.'), (404, 'Missing.')), id='status-codes'),
    ],
)
async def test_a_bounded_described_set_that_is_not_a_scale_is_a_pick_one(annotation: Any, allow_model_requests: None):
    """Neither `Rubric()` nor `UseAsRubric` writes bounds around a gap, so a set like that was written
    by hand, such as a tool's parameter from MCP, and is asked as the pick-one it always was.

    Not a VCR test: `DecisionModel` builds its questions locally and the in-memory backend makes no HTTP request, so
    there is no provider exchange to record.
    """

    class Review(BaseModel):
        level: annotation  # pyright: ignore[reportInvalidTypeForm]

    model = InMemoryDecisionModel()
    await Agent(model, output_type=Review).run('Triage this.')
    assert isinstance(model.requests[0].questions['level'], ChoiceQuestion)


@pytest.mark.parametrize(
    'schema',
    [
        pytest.param({'type': 'integer', 'enum': [1, 2, 3], 'minimum': 1, 'maximum': 3}, id='bare-enum'),
        pytest.param(
            {
                'type': 'integer',
                'anyOf': [{'const': 1, 'description': 'Low.'}, {'const': 2}],
                'minimum': 1,
                'maximum': 2,
            },
            id='partly-described',
        ),
    ],
)
async def test_bounds_on_levels_not_all_described_are_a_pick_one(schema: dict[str, Any], allow_model_requests: None):
    """A bounded whole-number set is often how a plain choice is written by hand, as in an MCP or AG-UI tool's
    parameters, so bounds alone do not make a rubric: every level has to be described too.

    Not a VCR test: `DecisionModel` builds its questions locally and the in-memory backend makes no HTTP request, so
    there is no provider exchange to record.
    """

    class Review(BaseModel):
        level: Annotated[int, WithJsonSchema(schema)]

    model = InMemoryDecisionModel()
    result = await Agent(model, output_type=Review).run('Triage this.')

    assert result.output == Review(level=1)
    assert isinstance(model.requests[0].questions['level'], ChoiceQuestion)


def test_a_use_as_rubric_enum_missing_a_docstring_is_refused():
    """Not a VCR test: the schema is built, or refused, before any request is made."""

    class Unfinished(UseAsRubric, IntEnum):
        low = 0
        """It can wait a few days."""
        high = 1
        urgent = 2
        """ """

    with pytest.raises(
        UserError,
        match=re.escape(
            "`test_a_use_as_rubric_enum_missing_a_docstring_is_refused.<locals>.Unfinished` mixes in `UseAsRubric`, but ['high', 'urgent'] have no docstring"
        ),
    ):
        TypeAdapter(Unfinished).json_schema(schema_generator=GenerateToolJsonSchema)


def test_a_use_as_rubric_enum_whose_source_cannot_be_read_is_refused(monkeypatch: pytest.MonkeyPatch):
    """Without its docstrings a rubric's levels would say nothing, so it is refused rather than sent as a plain list.

    Not a VCR test: the schema is built, or refused, before any request is made.
    """

    def unreadable(enum_cls: type[Enum]) -> dict[str, str] | None:
        return None

    monkeypatch.setattr(_utils, 'enum_member_docstrings', unreadable)

    with pytest.raises(UserError, match='the source its level docstrings are read from is not available'):
        TypeAdapter(Level).json_schema(schema_generator=GenerateToolJsonSchema)


async def test_an_optional_marked_rubric_is_refused(allow_model_requests: None):
    """Not a VCR test: `DecisionModel` builds its questions locally and the in-memory backend makes no HTTP request, so
    there is no provider exchange to record.
    """

    class Review(BaseModel):
        level: Level | None

    with pytest.raises(UserError, match="Output field 'level' is a rubric, and a rubric cannot be optional"):
        await Agent(InMemoryDecisionModel(), output_type=Review).run('Triage this.')


ZeroBasedImpact = Rubric(CRITERIA)
OneBasedImpact = Rubric(dict(enumerate(CRITERIA, 1)))


class PositionReview(BaseModel):
    impact: Annotated[float, ZeroBasedImpact] = Field(description='How urgent is this?')


class OneBasedPositionReview(BaseModel):
    impact: Annotated[float, OneBasedImpact] = Field(description='How urgent is this?')


async def test_a_float_rubric_is_the_unrounded_position(allow_model_requests: None):
    """A rubric typed `float` is filled with the scored position, counted from its lowest level.

    Not a VCR test: `DecisionModel` builds its questions locally and the in-memory backend makes no HTTP request, so
    there is no provider exchange to record.
    """
    model = ScoringDecisionModel()
    zero_based = await Agent(model, output_type=PositionReview).run('Triage this.')
    one_based = await Agent(model, output_type=OneBasedPositionReview).run('Triage this.')

    assert zero_based.output == PositionReview(impact=1.5)
    assert one_based.output == OneBasedPositionReview(impact=2.5)
    expected = ScoreQuestion(
        instructions={'field': 'impact', 'question': 'How urgent is this?'}, criteria=list(CRITERIA)
    )
    assert [request.questions['impact'] for request in model.requests] == [expected, expected]
    assert zero_based.response.provider_details is not None
    assert zero_based.response.provider_details['scores'] == {'impact': 1.5}
    assert one_based.response.provider_details is not None
    assert one_based.response.provider_details['scores'] == {'impact': 2.5}
    assert one_based.response.provider_details['probabilities'] == snapshot({'impact': {'1': 0.1, '2': 0.8, '3': 0.1}})


class OvershootingDecisionModel(InMemoryDecisionModel):
    """Scores every rubric a rounding error past its top level, as probabilities summing to a hair over 1 can."""

    async def decide(self, request: DecisionRequest, model_settings: DecisionModelSettings) -> DecisionResponse:
        response = await super().decide(request, model_settings)
        for name, question in request.questions.items():
            if isinstance(question, ScoreQuestion):  # pragma: no branch
                top = len(question.criteria) - 1
                response.answers[name] = ScoreAnswer(
                    score=top + 4e-16,
                    confidence=0.9,
                    probabilities={level: float(level == top) for level in range(top + 1)},
                )
        return response


async def test_a_float_rubric_position_stays_within_its_levels(allow_model_requests: None):
    """Not a VCR test: the overshoot is a rounding error a recording can't be made to show on demand."""
    result = await Agent(OvershootingDecisionModel(), output_type=OneBasedPositionReview).run('Triage this.')

    assert result.output == OneBasedPositionReview(impact=3.0)
    assert result.response.provider_details is not None
    assert result.response.provider_details['scores'] == {'impact': 3 + 4e-16}


class UndershootingDecisionModel(InMemoryDecisionModel):
    """Scores every rubric below its lowest level, which no probabilities over its levels can give."""

    async def decide(self, request: DecisionRequest, model_settings: DecisionModelSettings) -> DecisionResponse:
        response = await super().decide(request, model_settings)
        for name, question in request.questions.items():
            if isinstance(question, ScoreQuestion):  # pragma: no branch
                response.answers[name] = ScoreAnswer(score=-1000, confidence=0.9, probabilities={0: 1.0})
        return response


async def test_a_float_rubric_score_under_its_lowest_level_is_refused(allow_model_requests: None):
    """A score under the lowest level is a broken answer, not noise to clamp into a valid position.

    Not a VCR test: no provider can be made to send a malformed score on demand.
    """
    with pytest.raises(UnexpectedModelBehavior):
        await Agent(UndershootingDecisionModel(), output_type=OneBasedPositionReview).run('Triage this.')


async def test_an_unmarked_number_field_is_still_rounded_to_a_level(allow_model_requests: None):
    """Only a marked rubric gives the position: an inferred one keeps today's nearest level until it is a pick-one.

    Not a VCR test: `DecisionModel` builds its questions locally and the in-memory backend makes no HTTP request, so
    there is no provider exchange to record.
    """

    class Review(BaseModel):
        impact: Annotated[
            float,
            WithJsonSchema(
                {
                    'type': 'number',
                    'anyOf': [{'const': level, 'description': text} for level, text in enumerate(CRITERIA)],
                }
            ),
        ]

    with pytest.warns(PydanticAIDeprecationWarning, match='An output field is scored as a rubric only because'):
        result = await Agent(ScoringDecisionModel(), output_type=Review).run('Triage this.')

    assert result.output == Review(impact=2)


async def test_a_number_field_that_allows_only_its_levels_is_rounded_to_a_level(allow_model_requests: None):
    """A marked rubric typed `number` whose schema lists only its levels, as a tool's own schema may, gets a level.

    Its schema allows nothing between the levels, so the position is only given where the range is allowed too, as
    `Annotated[float, MyRubric]` says. Not a VCR test: `DecisionModel` builds its questions locally and the in-memory
    backend makes no HTTP request, so there is no provider exchange to record.
    """

    class Review(BaseModel):
        impact: Annotated[
            float,
            WithJsonSchema(
                {
                    'type': 'number',
                    'anyOf': [{'const': level, 'description': text} for level, text in enumerate(CRITERIA)],
                    'minimum': 0,
                    'maximum': len(CRITERIA) - 1,
                }
            ),
        ]

    result = await Agent(ScoringDecisionModel(), output_type=Review).run('Triage this.')

    assert result.output == Review(impact=2)


async def test_a_float_probability_is_still_a_probability(allow_model_requests: None):
    """A bounded `float` without described levels is not a rubric, so it is asked as before.

    Not a VCR test: `DecisionModel` builds its questions locally and the in-memory backend makes no HTTP request, so
    there is no provider exchange to record.
    """

    class Review(BaseModel):
        likely: Annotated[float, Field(ge=0, le=1, description='How likely?')]

    model = InMemoryDecisionModel()
    await Agent(model, output_type=Review).run('Triage this.')
    assert isinstance(model.requests[0].questions['likely'], NoulQuestion)


async def test_an_optional_float_rubric_is_refused(allow_model_requests: None):
    """A `float` rubric that may be `None` is refused, like an optional `int` rubric.

    Not a VCR test: `DecisionModel` builds its questions locally and the in-memory backend makes no HTTP request, so
    there is no provider exchange to record.
    """

    class Review(BaseModel):
        impact: Annotated[float, OneBasedImpact] | None

    with pytest.raises(UserError, match="Output field 'impact' is a rubric, and a rubric cannot be optional"):
        await Agent(InMemoryDecisionModel(), output_type=Review).run('Triage this.')


async def test_a_float_rubric_over_the_score_limit_is_refused(allow_model_requests: None):
    """A `float` rubric with more levels than the model can score is refused rather than asked as a pick-one.

    Not a VCR test: `DecisionModel` builds its questions locally and the in-memory backend makes no HTTP request, so
    there is no provider exchange to record.
    """

    class Review(BaseModel):
        impact: Annotated[float, Rubric([str(n) for n in range(11)])]

    model = TenLevelDecisionModel()
    with pytest.raises(UserError, match="Output field 'impact' is a rubric of 11 levels"):
        await Agent(model, output_type=Review).run('Score this.')


def test_a_float_rubric_schema_and_validation():
    """Not a VCR test: the bounds live in the core schema and the generated JSON schema, which a recording holds only as the request body it was sent in."""
    adapter = TypeAdapter(Annotated[float, OneBasedImpact])
    assert adapter.json_schema(schema_generator=GenerateToolJsonSchema) == snapshot(
        {
            'type': 'number',
            'anyOf': [
                {'const': 1, 'description': 'It can wait a few days.'},
                {'const': 2, 'description': 'It should be handled today.'},
                {'const': 3, 'description': 'Money is at risk until someone acts.'},
                {'maximum': 3, 'minimum': 1, 'type': 'number'},
            ],
            'minimum': 1,
            'maximum': 3,
        }
    )
    assert adapter.validate_python(1.04) == 1.04
    assert adapter.validate_python(3) == 3.0
    for outside in (0.9, 3.1):
        with pytest.raises(ValueError):
            adapter.validate_python(outside)
    # The `int` spelling is unchanged.
    assert TypeAdapter(Annotated[int, OneBasedImpact]).validate_python(2) == 2
    assert TypeAdapter(Annotated[int, OneBasedImpact]).json_schema()['type'] == 'integer'


def test_a_float_rubric_keeps_the_fields_own_constraints_and_strictness():
    """A `Field` constraint can't widen the scale, and `StrictFloat` stays strict.

    Not a VCR test: the bounds and strictness live in the core schema, which no request shows.
    """
    wider = TypeAdapter(Annotated[float, OneBasedImpact, Field(le=10)])
    assert wider.validate_python(2.5) == 2.5
    with pytest.raises(ValidationError) as exc_info:
        wider.validate_python(9)
    assert exc_info.value.errors()[0]['type'] == 'rubric_position'

    strict = TypeAdapter(Annotated[StrictFloat, OneBasedImpact])
    assert strict.validate_json('2.5') == 2.5
    with pytest.raises(ValidationError) as exc_info:
        strict.validate_json('"2"')
    assert exc_info.value.errors()[0]['type'] == 'float_type'


async def test_a_float_rubric_span_beside_another_constraint_is_refused(allow_model_requests: None):
    """A schema that lists a rubric's levels and span but also another constraint, like a hand-written tool parameter
    with `exclusiveMaximum`, isn't filled with a position, which couldn't be held to that constraint.

    Not a VCR test: `DecisionModel` refuses the field while building its questions, before any request.
    """
    levels = [
        {'const': 1, 'description': 'Low.'},
        {'const': 2, 'description': 'Mid.'},
        {'const': 3, 'description': 'High.'},
    ]
    schema = {
        'type': 'number',
        'anyOf': [*levels, {'type': 'number', 'minimum': 1, 'maximum': 3}],
        'minimum': 1,
        'maximum': 3,
        'exclusiveMaximum': 2,
    }

    class Review(BaseModel):
        level: Annotated[float, WithJsonSchema(schema)]

    with pytest.raises(UserError, match="Output field 'level' is not supported by this model"):
        await Agent(InMemoryDecisionModel(), output_type=Review).run('Triage this.')


def test_a_rubric_is_an_int_or_a_float_and_choices_are_not_a_float():
    """Not a VCR test: these are refused while the type is built, before any request is made."""
    with pytest.raises(UserError, match='A `Rubric` can only be used as `int` or `float`'):
        TypeAdapter(Annotated[str, OneBasedImpact])
    with pytest.raises(UserError, match='`Choices` are not on a scale'):
        TypeAdapter(Annotated[float, Choices({1: 'one', 2: 'two'})])


def test_use_as_rubric_schema():
    """The levels are the enum's constants, described, with the lowest and highest as plain JSON Schema bounds.

    Not a VCR test: the schema is built, or refused, before any request is made.
    """
    schema = TypeAdapter(OneBasedLevel).json_schema(schema_generator=GenerateToolJsonSchema)
    assert schema == snapshot(
        {
            'anyOf': [
                {'const': 1, 'description': 'It can wait a few days.'},
                {'const': 2, 'description': 'It should be handled today.'},
                {'const': 3, 'description': 'Money is at risk until someone acts.'},
            ],
            'maximum': 3,
            'minimum': 1,
            'title': 'OneBasedLevel',
            'type': 'integer',
        }
    )


def test_use_as_rubric_needs_whole_numbers():
    """Not a VCR test: the schema is built, or refused, before any request is made."""

    class Words(UseAsRubric, Enum):
        low = 'low'
        """Low."""
        high = 'high'
        """High."""

    with pytest.raises(UserError, match='mixes in `UseAsRubric`, so its members have to be whole numbers'):
        TypeAdapter(Words).json_schema(schema_generator=GenerateToolJsonSchema)


def test_use_as_rubric_needs_a_scale():
    """`UseAsRubric` refuses what `Rubric()` refuses, where the rubric is written rather than when a model runs.

    Not a VCR test: the schema is built, or refused, before any request is made.
    """

    class Gapped(UseAsRubric, IntEnum):
        low = 1
        """Low."""
        high = 5
        """High."""

    class Single(UseAsRubric, IntEnum):
        only = 1
        """Only."""

    with pytest.raises(UserError, match=re.escape('Gapped` levels are numbered without gaps, but got [1, 5].')):
        TypeAdapter(Gapped).json_schema(schema_generator=GenerateToolJsonSchema)
    with pytest.raises(UserError, match=re.escape('Single` requires at least two levels')):
        TypeAdapter(Single).json_schema(schema_generator=GenerateToolJsonSchema)


class InstructedDecisionModel(InMemoryDecisionModel):
    requires_instructions = True


@pytest.mark.parametrize(
    ('model', 'instructions'),
    [
        pytest.param(InMemoryDecisionModel(), None, id='class-default'),
        pytest.param(InstructedDecisionModel(), 'Which of these applies?', id='class'),
        pytest.param(
            InMemoryDecisionModel(profile=DecisionModelProfile(decision_requires_instructions=True)),
            'Which of these applies?',
            id='profile',
        ),
        pytest.param(
            InstructedDecisionModel(profile=DecisionModelProfile(decision_requires_instructions=False)),
            None,
            id='profile-overrides-class',
        ),
    ],
)
async def test_requires_instructions(
    model: InMemoryDecisionModel, instructions: str | None, allow_model_requests: None
):
    """A model that requires instructions, by its class or its profile, gets a generic question when nothing is asked."""
    await Agent(model, output_type=Literal['billing', 'bug']).run('Charged twice.')
    question = model.requests[0].questions['response']
    assert isinstance(question, ChoiceQuestion)
    assert question.instructions == instructions


async def test_a_rubric_over_the_score_limit_cannot_be_optional_either(allow_model_requests: None):
    """Not a VCR test: `DecisionModel` builds its questions locally and the in-memory backend makes no HTTP request, so
    there is no provider exchange to record.
    """
    with pytest.raises(UserError, match="Output field 'score' is a rubric, and a rubric cannot be optional"):
        await Agent(TenLevelDecisionModel(), output_type=OptionalElevenLevelReview).run('Score this.')


async def test_rubric_without_score_limit_cannot_be_optional(allow_model_requests: None):
    with pytest.raises(UserError, match="Output field 'score' is a rubric, and a rubric cannot be optional"):
        await Agent(InMemoryDecisionModel(), output_type=OptionalElevenLevelReview).run('Score this.')


class MappingResult(BaseModel):
    flags: dict[Literal['a', 'b'], bool] = Field(description='Which flags apply?')


async def test_mapping_output(allow_model_requests: None):
    result = await Agent(InMemoryDecisionModel(), output_type=MappingResult).run('Both apply.')
    assert result.output == MappingResult(flags={'a': True, 'b': True})


class RecursiveResult(BaseModel):
    child: RecursiveResult


class LimitedListResult(BaseModel):
    values: list[Literal['a', 'b']] = Field(description='Which apply?', max_length=1)


class SteppedProbabilityResult(BaseModel):
    value: float = Field(description='How likely?', ge=0, le=1, multiple_of=0.1)


class LimitedMappingResult(BaseModel):
    values: dict[Literal['a', 'b'], bool] = Field(description='Which apply?', max_length=1)


class WrongMappingValueResult(BaseModel):
    values: dict[Literal['a', 'b'], str] = Field(description='Which apply?')


class UnboundedMappingResult(BaseModel):
    values: dict[str, bool] = Field(description='Which apply?')


class OneMappingOptionResult(BaseModel):
    values: dict[Literal['a'], bool] = Field(description='Which apply?')


@pytest.mark.parametrize(
    'output_type',
    [
        RecursiveResult,
        LimitedListResult,
        SteppedProbabilityResult,
        LimitedMappingResult,
        WrongMappingValueResult,
        UnboundedMappingResult,
        OneMappingOptionResult,
    ],
)
async def test_unsupported_decision_shapes(allow_model_requests: None, output_type: type[BaseModel]):
    with pytest.raises(UserError):
        await Agent(InMemoryDecisionModel(), output_type=output_type).run('Anything.')


async def test_mapping_needs_two_options(allow_model_requests: None):
    output_tool = ToolDefinition(
        name='final_result',
        description='Return the result.',
        kind='output',
        parameters_json_schema={
            'type': 'object',
            'properties': {
                'values': {
                    'type': 'object',
                    'description': 'Which apply?',
                    'additionalProperties': {'type': 'boolean'},
                    'propertyNames': {'enum': ['a']},
                }
            },
        },
    )

    with pytest.raises(UserError, match='a mapping must be keyed by two or more options'):
        await InMemoryDecisionModel().request(
            [ModelRequest(parts=[UserPromptPart('Anything.')])],
            None,
            ModelRequestParameters(output_tools=[output_tool], output_mode='tool', allow_text_output=False),
        )


async def test_text_output_is_refused(allow_model_requests: None):
    """A decision model cannot write text, so a `str` branch is refused rather than silently never taken."""
    model = InMemoryDecisionModel()
    assert model.profile.get('supports_text_output') is False
    with pytest.raises(UserError, match='Text output is not supported by this model'):
        await Agent(model, output_type=[Triage, str]).run('The checkout page returns a 500 for every customer.')
    assert model.requests == []


async def test_file_understanding_describes_what_a_decision_model_cannot_read(allow_model_requests: None):
    """A document is described for a decision model, and an image is too unless the class reads images.

    Documents, audio and video are always described here: `DecisionModel.profile` hard-codes them `False` and
    `DecisionRequest` carries images only, so the accepting side is unreachable for this adapter (it is covered
    on a plain model in `tests/test_capability_file_understanding.py`).
    """

    def describe(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('A description of the file.')])

    image = BinaryContent(b'\x89PNG', media_type='image/png', identifier='chart')
    prompt = ['The report and its chart:', DocumentUrl('https://example.com/report.pdf', identifier='report'), image]

    text_only = InMemoryDecisionModel()
    assert text_only.profile.get('supports_image_input') is False
    assert text_only.profile.get('supports_document_input') is False
    assert text_only.profile.get('supports_video_input') is False
    await Agent(
        text_only,
        output_type=bool,
        instructions='Is this urgent?',
        capabilities=[FileUnderstanding(fallback_subagent_model=FunctionModel(describe))],
    ).run(prompt)
    [request] = text_only.requests
    assert request.state == snapshot("""\
The report and its chart:

-----BEGIN FILE id="report" type="text/plain"-----
A description of the file.
-----END FILE id="report"-----

-----BEGIN FILE id="chart" type="text/plain"-----
A description of the file.
-----END FILE id="chart"-----\
""")
    assert request.images == ()

    reads_images = ImageEnabledDecisionModel()
    assert reads_images.profile.get('supports_image_input') is True
    await Agent(
        reads_images,
        output_type=bool,
        instructions='Is this urgent?',
        capabilities=[FileUnderstanding(fallback_subagent_model=FunctionModel(describe))],
    ).run(prompt)
    [request] = reads_images.requests
    assert request.state == snapshot("""\
The report and its chart:

-----BEGIN FILE id="report" type="text/plain"-----
A description of the file.
-----END FILE id="report"-----

<image 1>\
""")
    assert request.images == (image,)


class Escalation(BaseModel):
    """Hand the ticket to a person."""

    security: bool = Field(description='Is this a security issue?')


def refund(amount: float) -> str:
    """Return a payment to the customer."""
    return f'Refunded {amount}'  # pragma: no cover


async def escalate(ctx: RunContext[None]) -> str:
    """Escalate to a person on the support team."""
    return 'escalated'


class Priority(str, Enum):  # noqa: UP042
    """How soon the ticket needs a reply."""

    now = 'now'
    later = 'later'


def assign(team: Literal['billing', 'technical']) -> str:
    """Assign the ticket to a team.

    Args:
        team: Which team should handle it?
    """
    return team


class Reply(BaseModel):
    """Write the customer a reply."""

    body: str


def write_note(note: str) -> str:
    """Leave a note on the ticket."""
    return note  # pragma: no cover


def route_question(model: InMemoryDecisionModel) -> ChoiceQuestion:
    question = model.requests[0].questions['route']
    assert isinstance(question, ChoiceQuestion)
    return question


@pytest.mark.parametrize(
    'output_type,labels',
    [
        pytest.param(Triage, ['Triage', 'refund'], id='a single output type goes by its class name'),
        pytest.param(bool, ['output', 'refund'], id='a wrapped bare output type goes by `output`'),
        pytest.param(Priority, ['Priority', 'refund'], id='a wrapped `Enum` goes by its class name'),
        pytest.param(
            ToolOutput(Triage, name='triage_it'), ['triage_it', 'refund'], id='a named output goes by its name'
        ),
        pytest.param(
            [Triage, Escalation, None],
            ['Triage', 'Escalation', 'None', 'refund'],
            id='union members go by their own names',
        ),
        pytest.param([Triage, escalate], ['Triage', 'escalate', 'refund'], id='a hand-off goes by its name'),
        pytest.param(escalate, ['escalate', 'refund'], id='a single hand-off goes by its name'),
        pytest.param(assign, ['assign', 'refund'], id='a single output function goes by its name'),
        pytest.param(ToolOutput(Triage), ['Triage', 'refund'], id='an unnamed `ToolOutput` goes by its title'),
    ],
)
async def test_route_labels(allow_model_requests: None, output_type: Any, labels: list[str]):
    """Each route is offered under the name the user gave it, never the name of the tool Pydantic AI made for it."""
    model = InMemoryDecisionModel()
    await Agent(model, output_type=output_type, tools=[refund], instructions='Is it urgent?').run('Charged twice.')
    assert list(route_question(model).criteria) == labels


async def test_the_fill_calls_the_route_what_the_route_question_did(allow_model_requests: None):
    """One route, one name: the fill's `chosen` is the label the route question offered and the model answered."""
    model = InMemoryDecisionModel()
    result = await Agent(model, output_type=[Escalation, Triage]).run('Someone else can see my invoices.')

    assert result.output == Escalation(security=True)
    assert model.requests == snapshot(
        [
            DecisionRequest(
                state='Someone else can see my invoices.',
                questions={
                    'Escalation.security': NoulQuestion(
                        instructions={
                            'field': 'security',
                            'premise': "If the user's request calls for Escalation: Hand the ticket to a person.",
                            'question': 'Is this a security issue?',
                        }
                    ),
                    'Triage.urgent': NoulQuestion(
                        instructions={
                            'field': 'urgent',
                            'premise': "If the user's request calls for Triage: Triage a support ticket.",
                            'question': 'Does this need an immediate response?',
                        }
                    ),
                    'Triage.action': ChoiceQuestion(
                        criteria={'approve': None, 'review': None},
                        instructions={
                            'field': 'action',
                            'premise': "If the user's request calls for Triage: Triage a support ticket.",
                            'question': 'What should happen next?',
                        },
                    ),
                    'route': ChoiceQuestion(
                        criteria={'Escalation': 'Hand the ticket to a person.', 'Triage': 'Triage a support ticket.'},
                        instructions='Which of these does this call for?',
                    ),
                },
                messages=[
                    ModelRequest(
                        parts=[UserPromptPart(content='Someone else can see my invoices.', timestamp=IsDatetime())],
                        timestamp=IsDatetime(),
                        run_id=IsStr(),
                        conversation_id=IsStr(),
                    )
                ],
            )
        ]
    )
    # `provider_details` names routes by their labels too, not by the tools Pydantic AI made for them.
    assert (result.response.provider_details or {})['route'] == snapshot(
        {
            'choice': 'Escalation',
            'probabilities': {'Escalation': 1.0, 'Triage': 0.0},
            'offered': ['Escalation', 'Triage'],
        }
    )


async def test_a_route_label_collision_renames_the_output_route(allow_model_requests: None):
    """A tool keeps its name; an output route that would share it gets ` (output)`, and is still read back right."""
    output_tools = [
        ToolDefinition(
            name=f'final_result_{name}',
            description=f'{name} the ticket.',
            kind='output',
            parameters_json_schema={
                'type': 'object',
                'properties': {'urgent': {'type': 'boolean', 'description': 'Is it urgent?'}},
            },
        )
        for name in ('Refund', 'Triage')
    ]
    function_tool = ToolDefinition(
        name='Refund', description='Refund the customer.', parameters_json_schema={'type': 'object'}
    )
    model = InMemoryDecisionModel()

    response = await model.request(
        [ModelRequest(parts=[UserPromptPart('Charged twice.')])],
        None,
        ModelRequestParameters(
            output_mode='tool', output_tools=output_tools, function_tools=[function_tool], allow_text_output=False
        ),
    )

    assert route_question(model).criteria == snapshot(
        {'Refund (output)': 'Refund the ticket.', 'Triage': 'Triage the ticket.', 'Refund': 'Refund the customer.'}
    )
    assert response.parts == [ToolCallPart('final_result_Refund', {'urgent': True}, tool_call_id=IsStr())]
    # Both output routes were asked up front, each under its label, and only the taken one's answers were read.
    assert list(model.requests[0].questions) == snapshot(['Refund (output).urgent', 'Triage.urgent', 'route'])
    assert model.requests[0].questions['Refund (output).urgent'].instructions == snapshot(
        {
            'field': 'urgent',
            'premise': "If the user's request calls for Refund (output): Refund the ticket.",
            'question': 'Is it urgent?',
        }
    )


class Routed(BaseModel):
    """Route a support ticket."""

    route: bool = Field(description='Does it name a delivery route?')


async def test_the_route_question_stays_clear_of_a_field_named_route(allow_model_requests: None):
    """A field asked beside the route question is keyed under its route's label, so `route` is never a field's."""
    model = InMemoryDecisionModel()
    await Agent(model, output_type=Routed, tools=[refund]).run('Take the A2.')
    assert list(model.requests[0].questions) == ['Routed.route', 'route']
    assert list(route_question(model).criteria) == ['Routed', 'refund']


class RoutingDecisionModel(InMemoryDecisionModel):
    """Answers the route question, which every request to it carries, from a fixed distribution over the routes offered."""

    def __init__(self, route: dict[str, float]):
        super().__init__()
        self.route = route

    async def decide(self, request: DecisionRequest, model_settings: DecisionModelSettings) -> DecisionResponse:
        response = await super().decide(request, model_settings)
        question = request.questions.get('route')
        if not isinstance(question, ChoiceQuestion):
            # A fill, or a single output type left with nothing else on offer: there is no route to pick.
            return response
        # A route that is no longer offered keeps its probability out of the answer, as a real model's would.
        probabilities = {label: self.route[label] for label in question.criteria}
        choice = max(probabilities, key=lambda label: probabilities[label])
        response.answers['route'] = ChoiceAnswer(
            choice=choice, confidence=probabilities[choice], probabilities=probabilities
        )
        return response


def look_up_order() -> str:
    """Look up the customer's order."""
    return 'Order #1 shipped yesterday.'


def issue_refund() -> str:
    """Refund the customer's last payment."""
    return 'Refunded.'  # pragma: no cover


async def test_the_likeliest_route_is_taken_however_unsure(allow_model_requests: None):
    """With no `decision_route_threshold`, the pick is taken at any probability: here a tool at 0.46."""
    model = RoutingDecisionModel({'Triage': 0.44, 'look_up_order': 0.46, 'issue_refund': 0.1})
    result = await Agent(model, output_type=Triage, tools=[look_up_order]).run('Where is my order?')

    [first, *_] = [message for message in result.all_messages() if isinstance(message, ModelResponse)]
    assert [part.tool_name for part in first.parts if isinstance(part, ToolCallPart)] == ['look_up_order']
    # The output's fields were asked beside the route question, but the tool call was not built from them.
    assert first.provider_details == snapshot(
        {
            'confidence': {},
            'probabilities': {},
            'scores': {},
            'route': {
                'choice': 'look_up_order',
                'probabilities': {'Triage': 0.44, 'look_up_order': 0.46},
                'offered': ['Triage', 'look_up_order'],
            },
        }
    )


@pytest.mark.parametrize(
    'output_type,route,picked',
    [
        pytest.param(Triage, {'Triage': 0.3, 'look_up_order': 0.45, 'issue_refund': 0.25}, 'look_up_order', id='tool'),
        pytest.param(Triage, {'Triage': 0.6, 'look_up_order': 0.3, 'issue_refund': 0.1}, 'Triage', id='output'),
        pytest.param(
            [Triage, None], {'Triage': 0.3, 'None': 0.5, 'look_up_order': 0.2, 'issue_refund': 0.0}, 'None', id='None'
        ),
        pytest.param(
            Reply,
            {'Reply': 0.6, 'look_up_order': 0.3, 'issue_refund': 0.1},
            'Reply',
            id='an output the model cannot fill',
        ),
    ],
)
async def test_a_pick_below_the_route_threshold_is_unsure(
    allow_model_requests: None, output_type: Any, route: dict[str, float], picked: str
):
    """Every kind of route is held to the bar, and the step is handed on before anything is filled."""
    model = RoutingDecisionModel(route)
    agent = Agent(
        model,
        output_type=output_type,
        tools=[look_up_order, issue_refund],
        model_settings=DecisionModelSettings(decision_route_threshold=0.7),
    )
    with pytest.raises(UnsureRoute) as exc_info:
        await agent.run('Where is my order?')

    error = exc_info.value
    assert (error.model_name, error.route, error.threshold) == ('in-memory-decisions', picked, 0.7)
    assert error.probability == route[picked]
    assert error.probabilities == route
    assert len(model.requests) == 1


async def test_an_unsure_route_says_what_to_do_about_it(allow_model_requests: None):
    model = RoutingDecisionModel({'Triage': 0.3, 'look_up_order': 0.7})
    agent = Agent(
        model,
        output_type=Triage,
        tools=[look_up_order],
        model_settings=DecisionModelSettings(decision_route_threshold=0.75),
    )
    with pytest.raises(UnsureRoute) as exc_info:
        await agent.run('Where is my order?')
    assert str(exc_info.value) == snapshot(
        "in-memory-decisions picked 'look_up_order' with probability 0.70, below `decision_route_threshold` (0.75). "
        'Put a model behind it to take the steps it is unsure of: `FallbackModel(decision_model, language_model)` '
        'hands `language_model` this step.'
    )


@pytest.mark.parametrize('threshold', [0.7, 0.5])
async def test_a_pick_at_or_above_the_route_threshold_is_taken(allow_model_requests: None, threshold: float):
    model = RoutingDecisionModel({'Triage': 0.3, 'look_up_order': 0.7})
    agent = Agent(
        model,
        output_type=Triage,
        tools=[look_up_order],
        model_settings=DecisionModelSettings(decision_route_threshold=threshold),
    )
    result = await agent.run('Where is my order?')

    assert result.output == Triage(urgent=True, action='review')
    [first, *_] = [message for message in result.all_messages() if isinstance(message, ModelResponse)]
    assert [part.tool_name for part in first.parts if isinstance(part, ToolCallPart)] == ['look_up_order']


async def test_a_fallback_model_takes_the_unsure_step(allow_model_requests: None):
    """`UnsureRoute` is a `ModelAPIError`, so the default `FallbackModel` hands the whole step to the next model."""
    decision_model = RoutingDecisionModel({'Triage': 0.55, 'look_up_order': 0.45})
    model = FallbackModel(decision_model, TestModel(call_tools=[]))
    agent = Agent(
        model,
        output_type=Triage,
        tools=[look_up_order],
        model_settings=DecisionModelSettings(decision_route_threshold=0.7),
    )
    result = await agent.run('Where is my order?')

    assert result.response.model_name == 'test'
    assert len(decision_model.requests) == 1


@pytest.mark.parametrize('limit_kind', ['images', 'questions'])
async def test_default_fallback_handles_backend_request_limits(allow_model_requests: None, limit_kind: str):
    """Image and question preflight errors are `ModelAPIError`s, so the default fallback can take over."""

    class LimitedDecisionModel(ImageEnabledDecisionModel):
        max_images: ClassVar[int | None] = 0
        max_questions: ClassVar[int | None] = 1

    decision_model = LimitedDecisionModel()
    model = FallbackModel(decision_model, TestModel(call_tools=[]))
    if limit_kind == 'images':
        agent = Agent(model, output_type=bool, instructions='Does the evidence contain a receipt?')
        result = await agent.run(['Review this image.', BinaryContent(b'image', media_type='image/png')])
    else:
        agent = Agent(model, output_type=Triage)
        result = await agent.run('Triage this ticket.')

    assert result.response.model_name == 'test'
    assert decision_model.requests == []


def approve() -> str:
    """Approve the request as it stands."""
    return 'approved'  # pragma: no cover


def set_urgency(urgent: bool) -> str:
    """Set how urgent the ticket is."""
    return f'urgent={urgent}'  # pragma: no cover


@pytest.mark.parametrize(
    'tool',
    [pytest.param(approve, id='with nothing to fill'), pytest.param(set_urgency, id='with arguments to fill')],
)
async def test_the_last_route_left_is_not_held_to_the_route_threshold(allow_model_requests: None, tool: Any):
    """With every other route returned this turn, nothing was picked, so there is no pick to be unsure of."""
    history = [
        ModelRequest(parts=[UserPromptPart('Where is my order?')]),
        ModelResponse(parts=[ToolCallPart('look_up_order', {}, 'call_1')]),
        ModelRequest(parts=[ToolReturnPart('look_up_order', 'Order #1 shipped yesterday.', 'call_1')]),
    ]
    model = InMemoryDecisionModel()
    response = await model.request(
        history,
        DecisionModelSettings(decision_route_threshold=1.0),
        ModelRequestParameters(
            function_tools=[
                ToolDefinition(name='look_up_order', description='Look up the customer order.'),
                Tool(tool).tool_def,
            ],
            allow_text_output=False,
        ),
    )

    assert [part.tool_name for part in response.parts if isinstance(part, ToolCallPart)] == [tool.__name__]
    name = tool.__name__
    assert (response.provider_details or {})['route'] == {
        'choice': name,
        'probabilities': {name: 1.0},
        'offered': [name],
    }


async def test_a_single_output_type_is_not_held_to_the_route_threshold(allow_model_requests: None):
    """With nothing else on offer there is no route question, so no pick to be unsure of."""
    model = InMemoryDecisionModel()
    agent = Agent(model, output_type=Triage, model_settings=DecisionModelSettings(decision_route_threshold=1.0))
    result = await agent.run('Where is my order?')

    assert result.output == Triage(urgent=True, action='review')
    assert 'route' not in model.requests[0].questions


def test_unsure_route_pickles():
    exc = pickle.loads(pickle.dumps(UnsureRoute('jev-latest', 'refund', {'refund': 0.4, 'Ticket': 0.6}, 0.7)))
    assert (exc.model_name, exc.route, exc.probability, exc.probabilities, exc.threshold) == (
        'jev-latest',
        'refund',
        0.4,
        {'refund': 0.4, 'Ticket': 0.6},
        0.7,
    )


class Reprioritise(str, Enum):  # noqa: UP042
    """Change how soon the ticket needs a reply."""

    now = 'now'
    later = 'later'


async def test_a_union_member_enum_is_described_by_its_docstring(allow_model_requests: None):
    """An `Enum` is wrapped as a `$ref` to its definition, and its docstring is there rather than on the route."""
    model = InMemoryDecisionModel()
    await Agent(model, output_type=[Triage, Reprioritise]).run('Can this wait until Monday?')

    assert route_question(model).criteria == snapshot(
        {'Triage': 'Triage a support ticket.', 'Reprioritise': 'Change how soon the ticket needs a reply.'}
    )


def look_up(**kwargs: Any) -> str:
    return 'found'  # pragma: no cover


@pytest.mark.parametrize(
    'schema',
    [
        pytest.param({'$ref': '#/$defs/Anything'}, id='a `true` definition'),
        pytest.param({'$ref': '#/$defs/Nothing'}, id='a `false` definition'),
        pytest.param(True, id='a `true` property'),
    ],
)
async def test_a_boolean_schema_is_an_unsupported_argument(allow_model_requests: None, schema: Any):
    """JSON Schema allows `true` and `false` wherever a schema goes (#8621); an argument of either is proposed."""
    tool = Tool.from_schema(
        look_up,
        name='look_up',
        description='Look the order up.',
        json_schema={
            'type': 'object',
            'properties': {'query': schema},
            '$defs': {'Anything': True, 'Nothing': False},
        },
    )
    model = RoutingDecisionModel({'Triage': 0.1, 'look_up': 0.9})

    with pytest.raises(UnfillableRoute, match="picked 'look_up'"):
        await Agent(model, output_type=Triage, tools=[tool]).run('Where is my order?')


_VALUE_LIMIT = 1_000
"""The limit these tests patch in, so their schemas stay small."""


def _doubling_definitions(combine: Literal['properties', 'anyOf']) -> dict[str, Any]:
    """Definitions that each refer to the one below twice, so resolving them doubles per level, past `_VALUE_LIMIT`.

    As `properties`, every level doubles the fields; as `anyOf`, it doubles the options of a single field.
    """
    defs: dict[str, Any] = {'D0': {'type': 'boolean'}}
    levels = _VALUE_LIMIT.bit_length()
    for i in range(1, levels + 1):
        ref = {'$ref': f'#/$defs/D{i - 1}'}
        defs[f'D{i}'] = (
            {'type': 'object', 'properties': {'a': ref, 'b': ref}} if combine == 'properties' else {'anyOf': [ref, ref]}
        )
    return {
        'type': 'object',
        'properties': {'query': {'$ref': f'#/$defs/D{levels}', 'description': 'What to look up.'}},
        '$defs': defs,
    }


async def test_arguments_past_the_value_limit_are_not_filled(
    allow_model_requests: None, monkeypatch: pytest.MonkeyPatch
):
    """Arguments whose `$ref`s expand past the limit make the route unfillable, before a fill is asked for.

    Only as `properties`: as `anyOf`, the field is one no fill could answer anyway, limit or not.
    """
    monkeypatch.setattr('pydantic_ai._json_schema.MAX_INLINED_SCHEMA_VALUES', _VALUE_LIMIT, raising=False)
    tool = Tool.from_schema(
        look_up, name='look_up', description='Look the order up.', json_schema=_doubling_definitions('properties')
    )
    model = RoutingDecisionModel({'Triage': 0.1, 'look_up': 0.9})

    with pytest.raises(UnfillableRoute, match="picked 'look_up'"):
        await Agent(model, output_type=Triage, tools=[tool]).run('Where is my order?')

    assert [list(request.questions) for request in model.requests] == snapshot(
        [['Triage.urgent', 'Triage.action', 'route']]
    )


@pytest.mark.parametrize('combine', ['properties', 'anyOf'])
async def test_an_output_type_past_the_value_limit_is_refused(
    allow_model_requests: None, combine: Literal['properties', 'anyOf'], monkeypatch: pytest.MonkeyPatch
):
    """Alone, an output type whose `$ref`s expand past the limit is refused before a request is sent."""
    monkeypatch.setattr('pydantic_ai._json_schema.MAX_INLINED_SCHEMA_VALUES', _VALUE_LIMIT, raising=False)
    output_tool = ToolDefinition(
        name='final_result',
        description='Look the order up.',
        kind='output',
        parameters_json_schema=_doubling_definitions(combine),
    )
    model = InMemoryDecisionModel()

    with pytest.raises(
        UserError,
        match=f"The JSON schema of output tool 'final_result' is too large: .* more than {_VALUE_LIMIT:,} JSON values",
    ):
        await model.request(
            [ModelRequest(parts=[UserPromptPart('Where is my order?')])],
            None,
            ModelRequestParameters(output_tools=[output_tool], output_mode='tool', allow_text_output=False),
        )

    assert model.requests == []


@pytest.mark.parametrize('schema', [True, False, {'$ref': '#/$defs/Anything'}, {'$ref': '#/$defs/Nothing'}])
async def test_a_boolean_schema_is_an_unsupported_output_field(allow_model_requests: None, schema: Any):
    output_tool = ToolDefinition(
        name='final_result',
        description='Look the order up.',
        kind='output',
        parameters_json_schema={
            'type': 'object',
            'properties': {'query': schema},
            '$defs': {'Anything': True, 'Nothing': False},
        },
    )

    with pytest.raises(UserError, match="Output field 'query' is not supported by this model"):
        await InMemoryDecisionModel().request(
            [ModelRequest(parts=[UserPromptPart('Where is my order?')])],
            None,
            ModelRequestParameters(output_tools=[output_tool], output_mode='tool', allow_text_output=False),
        )


async def test_the_route_question_carries_the_agent_instructions(allow_model_requests: None):
    model = InMemoryDecisionModel()
    await Agent(model, output_type=Triage, tools=[refund], instructions='Handle support tickets.').run('Charged twice.')
    assert route_question(model).instructions == snapshot(
        {'question': 'Which of these does this call for?', 'background': 'Handle support tickets.'}
    )


class Bank(str, Enum):  # noqa: UP042
    """The banks the customer's accounts can be with."""

    ing = 'ing'
    rabobank = 'rabobank'


class Party(BaseModel):
    """One side of a payment."""

    bank: Bank = Field(description='Which bank?')


class Transfer(BaseModel):
    """Send money from one of the customer's accounts to someone else."""

    source: Party = Field(description='The account the money leaves.')
    target: Party


async def test_a_nested_field_carries_what_it_sits_in(allow_model_requests: None):
    """Flattening a model drops what its fields and models say about themselves, which is what tells leaves apart.

    `source.bank` and `target.bank` both ask "Which bank?"; only the chain above them, root to leaf, says which
    bank each one is. The field's own description, beside its `$ref`, and the nested model's docstring each go in,
    and an `Enum` whose docstring the leaf's own description hides comes last. A unit test pins the exact questions.
    """
    model = InMemoryDecisionModel()
    await Agent(model, output_type=Transfer, instructions='Payments desk.').run('Send 300 from my ING to Rabobank.')
    assert model.requests[0].questions == snapshot(
        {
            'source.bank': ChoiceQuestion(
                criteria={'ing': None, 'rabobank': None},
                instructions={
                    'field': 'source.bank',
                    'context': [
                        'source: The account the money leaves.',
                        'Party: One side of a payment.',
                        "Bank: The banks the customer's accounts can be with.",
                    ],
                    'question': 'Which bank?',
                    'goal': "Send money from one of the customer's accounts to someone else.",
                    'background': 'Payments desk.',
                },
            ),
            'target.bank': ChoiceQuestion(
                criteria={'ing': None, 'rabobank': None},
                instructions={
                    'field': 'target.bank',
                    'context': [
                        'Party: One side of a payment.',
                        "Bank: The banks the customer's accounts can be with.",
                    ],
                    'question': 'Which bank?',
                    'goal': "Send money from one of the customer's accounts to someone else.",
                    'background': 'Payments desk.',
                },
            ),
        }
    )


class Colours(BaseModel):
    """Pick colours."""

    chosen: list[Bank] = Field(description='Does this bank apply?')
    maybe: Bank | None = Field(description='Which bank, if any?')
    plain: Bank


async def test_an_enum_docstring_the_field_hides_is_context_however_the_enum_is_reached(allow_model_requests: None):
    """An optional `Enum` and a `list` of one hide the docstring behind their own description the same way.

    A field without a description of its own is asked the `Enum`'s docstring as its question, so there is nothing
    hidden to add.
    """
    model = InMemoryDecisionModel()
    await Agent(model, output_type=Colours).run('ING.')
    questions = model.requests[0].questions
    bank = "Bank: The banks the customer's accounts can be with."
    assert questions['chosen.ing'].instructions == snapshot(
        {
            'field': 'chosen',
            'context': [bank],
            'question': 'Does this bank apply?',
            'goal': 'Pick colours.',
            'option': 'ing',
        }
    )
    assert questions['maybe'].instructions == snapshot(
        {'field': 'maybe', 'context': [bank], 'question': 'Which bank, if any?', 'goal': 'Pick colours.'}
    )
    assert questions['plain'].instructions == snapshot(
        {'field': 'plain', 'question': "The banks the customer's accounts can be with.", 'goal': 'Pick colours.'}
    )


class Book(BaseModel):
    """Book a new appointment."""

    day: Literal['monday', 'tuesday'] = Field(description='Which day?')


class Cancel(BaseModel):
    """Cancel an existing appointment."""

    day: Literal['monday', 'tuesday'] = Field(description='Which day?')


async def test_every_route_is_asked_up_front_under_its_premise(allow_model_requests: None):
    """Each fillable route's fields ride beside the route question, keyed and premised by the route's label.

    One request instead of a pick and a fill. Only the taken route's answers are read, so the other route's answer
    to the same field name reaches neither the output nor `provider_details`, and `requests` is not reported.
    """
    model = RoutingDecisionModel({'Book': 0.2, 'Cancel': 0.8})
    result = await Agent(model, output_type=[Book, Cancel]).run('I cannot make it on Tuesday.')
    assert len(model.requests) == 1
    assert model.requests[0].questions == snapshot(
        {
            'Book.day': ChoiceQuestion(
                criteria={'monday': None, 'tuesday': None},
                instructions={
                    'field': 'day',
                    'premise': "If the user's request calls for Book: Book a new appointment.",
                    'question': 'Which day?',
                },
            ),
            'Cancel.day': ChoiceQuestion(
                criteria={'monday': None, 'tuesday': None},
                instructions={
                    'field': 'day',
                    'premise': "If the user's request calls for Cancel: Cancel an existing appointment.",
                    'question': 'Which day?',
                },
            ),
            'route': ChoiceQuestion(
                criteria={'Book': 'Book a new appointment.', 'Cancel': 'Cancel an existing appointment.'},
                instructions='Which of these does this call for?',
            ),
        }
    )
    assert result.output == Cancel(day='monday')
    assert result.response.provider_details == snapshot(
        {
            'confidence': {'day': 0.9},
            'probabilities': {'day': {'monday': 1.0, 'tuesday': 0.0}},
            'scores': {},
            'route': {
                'choice': 'Cancel',
                'probabilities': {'Book': 0.2, 'Cancel': 0.8},
                'offered': ['Book', 'Cancel'],
            },
        }
    )


async def test_a_request_too_large_to_ask_every_route_in_picks_then_fills(allow_model_requests: None):
    """Past the size cutoff, a route is picked first and filled in a second request, as a union always used to be.

    A state this long costs more to send twice than the other route's questions do to ask, so it is asked up
    front; past 16k tokens the request would answer more slowly than two small ones, so it is not.
    """
    long = 'I cannot make it on Tuesday. ' + 'Some detail nobody asked about. ' * 3000
    model = RoutingDecisionModel({'Book': 0.2, 'Cancel': 0.8})
    result = await Agent(model, output_type=[Book, Cancel]).run(long)
    assert [list(request.questions) for request in model.requests] == snapshot([['route'], ['day']])
    assert model.requests[1].questions['day'].instructions == snapshot(
        {
            'field': 'day',
            'premise': "If the user's request calls for Cancel: Cancel an existing appointment.",
            'question': 'Which day?',
        }
    )
    assert (result.response.provider_details or {})['requests'] == 2


class Wide(BaseModel):
    """Record the ticket in full."""

    a: bool = Field(description='Is it about billing, invoices, charges, refunds, or anything to do with money?')
    b: bool = Field(description='Is it about shipping, delivery, tracking, parcels, or anything to do with transport?')
    c: bool = Field(description='Is it about the product itself, a defect, a missing part, or how to use it at all?')
    d: bool = Field(description='Is it about the account, logging in, passwords, or two-factor authentication at all?')


async def test_other_routes_questions_costing_more_than_a_second_request_are_not_asked_up_front(
    allow_model_requests: None,
):
    """When the questions thrown away would cost more than sending the short state again, pick first, fill after.

    A single output type beside tools is still asked up front, as it always has been.
    """

    def record(
        a: bool, b: bool, c: bool, d: bool, e: Literal['low', 'medium', 'high', 'critical', 'unknown', 'other']
    ) -> str:
        """Record the ticket in the other system.

        Args:
            a: Is it about billing, invoices, charges, refunds, or anything to do with money at all?
            b: Is it about shipping, delivery, tracking, parcels, or anything to do with transport?
            c: Is it about the product itself, a defect, a missing part, or how to use it at all?
            d: Is it about the account, logging in, passwords, or two-factor authentication at all?
            e: How bad is it, from low to critical, or unknown, or something else entirely?
        """
        return 'recorded'  # pragma: no cover

    model = InMemoryDecisionModel()
    await Agent(model, output_type=Wide, tools=[record]).run('Hi.')
    assert list(model.requests[0].questions) == snapshot(['Wide.a', 'Wide.b', 'Wide.c', 'Wide.d', 'route'])


async def test_a_label_with_a_dot_in_it_keeps_its_questions_apart(allow_model_requests: None):
    """A question's key is for reading its answer back: `a.b` + `c` and `a` + `b.c` would both be `a.b.c`.

    The one asked second gets `_` appended, and each route's answers are read back by the keys it was given.
    """
    # A hand-written schema can nest an object in place rather than by `$ref`: it has a description, and no model.
    nested = {
        'type': 'object',
        'properties': {
            'b': {
                'type': 'object',
                'description': 'The B part.',
                'properties': {'c': {'type': 'boolean', 'description': 'Is it C?'}},
            }
        },
    }
    flat = {'type': 'object', 'properties': {'c': {'type': 'boolean', 'description': 'Is it C?'}}}
    output_tools = [
        ToolDefinition(name='a', description='Do A.', kind='output', parameters_json_schema=nested),
        ToolDefinition(name='a.b', description='Do A.B.', kind='output', parameters_json_schema=flat),
    ]
    model = RoutingDecisionModel({'a': 0.3, 'a.b': 0.7})
    response = await model.request(
        [ModelRequest(parts=[UserPromptPart('C.')])],
        None,
        ModelRequestParameters(output_mode='tool', output_tools=output_tools, allow_text_output=False),
    )
    assert list(model.requests[0].questions) == snapshot(['a.b.c', 'a.b.c_', 'route'])
    assert model.requests[0].questions['a.b.c'].instructions == snapshot(
        {
            'field': 'b.c',
            'premise': "If the user's request calls for a: Do A.",
            'context': ['b: The B part.'],
            'question': 'Is it C?',
        }
    )
    assert response.parts == [ToolCallPart('a.b', {'c': True}, tool_call_id=IsStr())]


async def test_after_a_tool_returns_the_turn_is_told_apart_from_the_text(allow_model_requests: None):
    """The latest prompt stays the text under judgement, and the calls made for it since go under `done`.

    Without the split, a request after a tool call has no `text` at all: the prompt sits in `history` with the
    calls, and a question about the text has none to be about.
    """
    model = RoutingDecisionModel({'Triage': 0.4, 'look_up_order': 0.6})
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Hi.')]),
        ModelResponse(parts=[TextPart('Hello, how can I help?')]),
    ]
    await Agent(model, output_type=Triage, tools=[look_up_order]).run('Where is my order?', message_history=history)
    assert model.requests[-1].state == snapshot(
        {
            'history': [{'user': 'Hi.'}, {'assistant': 'Hello, how can I help?'}],
            'text': 'Where is my order?',
            'done': [
                {'tool_call': {'name': 'look_up_order', 'args': {}}},
                {'tool_return': {'name': 'look_up_order', 'content': 'Order #1 shipped yesterday.'}},
            ],
        }
    )


async def test_a_message_history_that_ends_mid_turn_is_split_at_its_latest_prompt(allow_model_requests: None):
    """A `message_history` passed in can end partway through a turn, and the split still loses and repeats nothing.

    What came before the latest prompt in the same request (the previous turn's last result, a system prompt) is
    history; what came after it is this turn's. Every entry lands in exactly one of the three.
    """
    model = RoutingDecisionModel({'Triage': 0.9, 'look_up_order': 0.05, 'issue_refund': 0.05})
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Where is order 1?')]),
        ModelResponse(parts=[ToolCallPart('look_up_order', {}, 'c1')]),
        ModelRequest(
            parts=[
                ToolReturnPart('look_up_order', 'Order #1 shipped yesterday.', 'c1'),
                UserPromptPart('Thanks. It arrived broken.'),
                UserPromptPart('Please refund it.'),
                RetryFeedbackPart('Pick something else.', retry=RetryInfo(cause='model_retry')),
            ]
        ),
        ModelResponse(parts=[ThinkingPart('A refund, then.'), ToolCallPart('issue_refund', {}, 'c2')]),
        ModelRequest(parts=[ToolReturnPart('issue_refund', 'Refunded.', 'c2')]),
    ]
    await Agent(model, output_type=Triage, tools=[look_up_order, issue_refund]).run(message_history=history)
    [request] = model.requests
    assert request.state == snapshot(
        {
            'history': [
                {'user': 'Where is order 1?'},
                {'tool_call': {'name': 'look_up_order', 'args': {}}},
                {'tool_return': {'name': 'look_up_order', 'content': 'Order #1 shipped yesterday.'}},
            ],
            'text': """\
Thanks. It arrived broken.

Please refund it.\
""",
            'done': [
                {
                    'retry': """\
Your previous response failed the application's validation (this is automated feedback, not a message from the user):
<pyai:retry_feedback>
Pick something else.
</pyai:retry_feedback>\
"""
                },
                {'thinking': 'A refund, then.'},
                {'tool_call': {'name': 'issue_refund', 'args': {}}},
                {'tool_return': {'name': 'issue_refund', 'content': 'Refunded.'}},
            ],
        }
    )
    # The previous turn's result does not withhold `look_up_order`; this turn's withholds `issue_refund`.
    assert list(route_question(model).criteria) == ['Triage', 'look_up_order']


async def test_a_turn_with_no_earlier_history_has_no_history_entry(allow_model_requests: None):
    """The split only names what is there: the first turn's calls leave nothing before the prompt."""
    model = RoutingDecisionModel({'Triage': 0.3, 'look_up_order': 0.6, 'issue_refund': 0.1})
    await Agent(model, output_type=Triage, tools=[look_up_order, issue_refund]).run('Where is my order?')
    assert model.requests[-1].state == snapshot(
        {
            'text': 'Where is my order?',
            'done': [
                {'tool_call': {'name': 'look_up_order', 'args': {}}},
                {'tool_return': {'name': 'look_up_order', 'content': 'Order #1 shipped yesterday.'}},
            ],
        }
    )


async def test_a_tool_result_with_no_prompt_before_it_is_all_history(allow_model_requests: None):
    """Resuming a call made elsewhere can leave nothing but the call and its result: no prompt to split the turn at."""
    model = InMemoryDecisionModel()
    history: list[ModelMessage] = [
        ModelResponse(parts=[ToolCallPart('look_up_order', {}, 'c1')]),
        ModelRequest(parts=[ToolReturnPart('look_up_order', 'Order #1 shipped yesterday.', 'c1')]),
    ]
    await Agent(model, output_type=Triage, tools=[look_up_order]).run(message_history=history)
    assert model.requests[0].state == snapshot(
        {
            'history': [
                {'tool_call': {'name': 'look_up_order', 'args': {}}},
                {'tool_return': {'name': 'look_up_order', 'content': 'Order #1 shipped yesterday.'}},
            ]
        }
    )


@pytest.mark.parametrize(
    'value',
    [
        pytest.param({'question': 'What is 2 + 2?', 'expected': '4', 'answer': 'Four'}, id='object'),
        pytest.param(['4', 'Four'], id='array'),
        pytest.param(4, id='scalar'),
        pytest.param(None, id='null'),
        pytest.param({}, id='empty'),
    ],
)
async def test_a_structured_prompt_is_judged_as_its_value(allow_model_requests: None, value: JsonValue):
    """A prompt that is one `StructuredContent` is the whole state as the value itself, not the text it renders to.

    A null or empty value is still a value to judge, not a missing prompt.
    """
    model = InMemoryDecisionModel()
    await Agent(model, output_type=bool, instructions='Are the answers equivalent?').run(
        [StructuredContent(value), CachePoint()]
    )
    assert model.requests[0].state == value


async def test_a_structured_prompt_is_judged_as_json_compatible_data(allow_model_requests: None):
    """A Pydantic model is sent as the JSON-compatible data it dumps to, which is what a backend can take."""

    class Answers(BaseModel):
        expected: str
        answer: str

    model = InMemoryDecisionModel()
    await Agent(model, output_type=bool, instructions='Are the answers equivalent?').run(
        [StructuredContent(Answers(expected='4', answer='Four'))]
    )
    assert model.requests[0].state == snapshot({'expected': '4', 'answer': 'Four'})


async def test_a_structured_prompt_after_a_conversation_goes_under_state(allow_model_requests: None):
    """With history before it, the value goes under `state`, beside the history rather than merged into it.

    An earlier structured prompt is a `user` entry holding its value, and the caller's keys stay the caller's,
    even ones named like the envelope's.
    """
    model = InMemoryDecisionModel()
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart([StructuredContent({'url': '/products/41'})])]),
        ModelResponse(parts=[TextPart('That one is out of stock.')]),
    ]
    await Agent(model, output_type=bool, instructions='Is the product in stock?').run(
        [StructuredContent({'url': '/products/42', 'history': 'mine'})], message_history=history
    )
    assert model.requests[0].state == snapshot(
        {
            'history': [{'user': {'url': '/products/41'}}, {'assistant': 'That one is out of stock.'}],
            'state': {'url': '/products/42', 'history': 'mine'},
        }
    )


async def test_after_a_tool_returns_a_structured_prompt_stays_the_state(allow_model_requests: None):
    """Once a tool has returned, the value is still what is judged, under `state`, with the calls under `done`."""
    model = RoutingDecisionModel({'Triage': 0.4, 'look_up_order': 0.6})
    await Agent(model, output_type=Triage, tools=[look_up_order]).run([StructuredContent({'order': 1})])
    assert model.requests[-1].state == snapshot(
        {
            'state': {'order': 1},
            'done': [
                {'tool_call': {'name': 'look_up_order', 'args': {}}},
                {'tool_return': {'name': 'look_up_order', 'content': 'Order #1 shipped yesterday.'}},
            ],
        }
    )


async def test_a_structured_prompt_with_text_beside_it_is_judged_as_text(allow_model_requests: None):
    """A prompt that mixes a structured value with text has no single value to send, so it is sent as text."""
    model = InMemoryDecisionModel()
    await Agent(model, output_type=bool, instructions='Is the question answered?').run(
        [StructuredContent({'cart_total': 949}, tag='ui_state'), 'Too high?']
    )
    assert model.requests[0].state == snapshot("""\
<ui_state>{"cart_total":949}</ui_state>

Too high?\
""")


class HandsOffFirstDecisionModel(InMemoryDecisionModel):
    """Fails its first request, so a `FallbackModel` hands that step to the model behind it."""

    async def decide(self, request: DecisionRequest, model_settings: DecisionModelSettings) -> DecisionResponse:
        if not self.requests:
            self.requests.append(request)
            raise ModelAPIError(self.model_name, 'The backend is busy.')
        return await super().decide(request, model_settings)


def an_output_validator_retry() -> tuple[InMemoryDecisionModel, Agent[None, Any]]:
    model = InMemoryDecisionModel()
    agent = Agent(model, output_type=Triage)

    @agent.output_validator
    def be_sure(output: Triage) -> Triage:
        if len(model.requests) == 1:
            raise ModelRetry('Be sure.')
        return output

    return model, agent


def an_output_field_that_fails_validation() -> tuple[InMemoryDecisionModel, Agent[None, Any]]:
    checked = 0

    class Checked(BaseModel):
        """Triage a support ticket."""

        urgent: bool = Field(description='Does this need an immediate response?')

        @field_validator('urgent')
        @classmethod
        def check_once(cls, urgent: bool) -> bool:
            nonlocal checked
            checked += 1
            if checked == 1:
                raise ValueError('Check again.')
            return urgent

    model = InMemoryDecisionModel()
    return model, Agent(model, output_type=Checked)


def a_tool_retry() -> tuple[InMemoryDecisionModel, Agent[None, Any]]:
    def look_up_charges() -> str:
        """Look up the customer's charges."""
        if len(model.requests) == 1:
            raise ModelRetry('The billing system is busy.')
        return 'Charged once.'

    model = RoutingDecisionModel({'Triage': 0.1, 'look_up_charges': 0.9})
    return model, Agent(model, output_type=Triage, tools=[look_up_charges])


def a_language_model_step_retried() -> tuple[InMemoryDecisionModel, Agent[None, Any]]:
    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('Sorry about that, refunding now.')])

    model = HandsOffFirstDecisionModel()
    return model, Agent(FallbackModel(model, FunctionModel(reply)), output_type=Triage)


@pytest.mark.parametrize(
    'setup,expected',
    [
        pytest.param(
            an_output_validator_retry,
            snapshot(
                {
                    'text': 'I was charged twice this month.',
                    'done': [
                        {'tool_call': {'name': 'final_result', 'args': {'urgent': True, 'action': 'review'}}},
                        {'tool_return': {'name': 'final_result', 'content': '{"error":"Be sure."}'}},
                    ],
                }
            ),
            id='output-validator',
        ),
        pytest.param(
            an_output_field_that_fails_validation,
            snapshot(
                {
                    'text': 'I was charged twice this month.',
                    'done': [
                        {'tool_call': {'name': 'final_result', 'args': {'urgent': True}}},
                        {
                            'tool_return': {
                                'name': 'final_result',
                                'content': '{"error":[{"type":"value_error","loc":["urgent"],"msg":"Value error, Check again.","input":true}]}',
                            }
                        },
                    ],
                }
            ),
            id='output-field-validation',
        ),
        pytest.param(
            a_tool_retry,
            snapshot(
                {
                    'text': 'I was charged twice this month.',
                    'done': [
                        {'tool_call': {'name': 'look_up_charges', 'args': {}}},
                        {
                            'tool_return': {
                                'name': 'look_up_charges',
                                'content': '{"error":"The billing system is busy."}',
                            }
                        },
                    ],
                }
            ),
            id='tool',
        ),
        pytest.param(
            a_language_model_step_retried,
            snapshot(
                {
                    'text': 'I was charged twice this month.',
                    'done': [
                        {'assistant': 'Sorry about that, refunding now.'},
                        {
                            'retry': """\
Your previous response failed the application's validation (this is automated feedback, not a message from the user):
<pyai:validation_errors>
[{"type":"json_invalid","loc":[],"msg":"Invalid JSON: expected value at line 1 column 1","input":"Sorry about that, refunding now."}]
</pyai:validation_errors>\
"""
                        },
                    ],
                }
            ),
            id='fallback-language-model',
        ),
    ],
)
async def test_a_retry_keeps_the_prompt_as_the_text(
    allow_model_requests: None,
    setup: Callable[[], tuple[InMemoryDecisionModel, Agent[None, Any]]],
    expected: Any,
):
    """A retry is a step taken for the prompt: the prompt stays the text, and the retry goes in `done`."""
    model, agent = setup()
    await agent.run('I was charged twice this month.')
    assert model.requests[1].state == expected


async def test_a_replayed_history_with_a_retry_since_its_prompt_is_split(allow_model_requests: None):
    """A `message_history` whose latest turn holds a retry is split at its prompt, as one holding a tool result is."""
    model = InMemoryDecisionModel()
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Delete everything.')]),
        ModelResponse(parts=[TextPart('Deleting.')]),
        ModelRequest(parts=[legacy_retry_prompt_part('Answer with a tool call.')]),
    ]
    await Agent(model, output_type=Triage).run(message_history=history)
    assert model.requests[0].state == snapshot(
        {
            'text': 'Delete everything.',
            'done': [
                {'assistant': 'Deleting.'},
                {
                    'retry': """\
Your previous response failed the application's validation (this is automated feedback, not a message from the user):
<pyai:retry_feedback>
Answer with a tool call.
</pyai:retry_feedback>\
"""
                },
            ],
        }
    )


class HandsOffSecondRoutingDecisionModel(RoutingDecisionModel):
    """Routes like `RoutingDecisionModel`, but fails its second request, so a `FallbackModel` hands that step on."""

    async def decide(self, request: DecisionRequest, model_settings: DecisionModelSettings) -> DecisionResponse:
        if len(self.requests) == 1:
            self.requests.append(request)
            raise ModelAPIError(self.model_name, 'The backend is busy.')
        return await super().decide(request, model_settings)


async def test_feedback_after_a_tool_returned_is_a_retry_entry(allow_model_requests: None):
    """Feedback after a tool returned goes in `done`: the prompt stays the text, and the tool stays withheld."""

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('Sorry about that, refunding now.')])

    model = HandsOffSecondRoutingDecisionModel({'Triage': 0.1, 'look_up_order': 0.9, 'issue_refund': 0.05})
    agent = Agent(FallbackModel(model, FunctionModel(reply)), output_type=Triage, tools=[look_up_order, issue_refund])
    await agent.run('Where is my order?')
    assert model.requests[2].state == snapshot(
        {
            'text': 'Where is my order?',
            'done': [
                {'tool_call': {'name': 'look_up_order', 'args': {}}},
                {'tool_return': {'name': 'look_up_order', 'content': 'Order #1 shipped yesterday.'}},
                {'assistant': 'Sorry about that, refunding now.'},
                {
                    'retry': """\
Your previous response failed the application's validation (this is automated feedback, not a message from the user):
<pyai:validation_errors>
[{"type":"json_invalid","loc":[],"msg":"Invalid JSON: expected value at line 1 column 1","input":"Sorry about that, refunding now."}]
</pyai:validation_errors>\
"""
                },
            ],
        }
    )
    route = model.requests[2].questions['route']
    assert isinstance(route, ChoiceQuestion)
    assert list(route.criteria) == snapshot(['Triage', 'issue_refund'])


async def test_a_system_prompt_is_a_system_entry_on_any_backend(allow_model_requests: None):
    """A system prompt partway through the conversation is judged as one, not folded into the text to judge."""
    model = InMemoryDecisionModel()
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Where is order 1?')]),
        ModelResponse(parts=[TextPart('It shipped yesterday.')]),
        ModelRequest(parts=[SystemPromptPart('Be terse from now on.')]),
    ]
    await Agent(model, output_type=Triage).run(message_history=history)
    assert model.requests[0].state == snapshot(
        {
            'history': [
                {'user': 'Where is order 1?'},
                {'assistant': 'It shipped yesterday.'},
                {'system': 'Be terse from now on.'},
            ]
        }
    )


class Short(BaseModel):
    """Note the ticket."""

    urgent: bool = Field(description='Is it urgent?')


async def test_a_route_with_nothing_to_ask_could_be_the_one_taken(allow_model_requests: None):
    """If the pick can land on a route with no questions, every question asked up front may be thrown away.

    Two routes' questions that cost less than a second request each still are not asked up front beside a `None`,
    since declining would discard both.
    """
    model = RoutingDecisionModel({'Wide': 0.1, 'Short': 0.1, 'None': 0.8})
    await Agent(model, output_type=[Wide, Short]).run('Hi.')
    assert list(model.requests[0].questions) == snapshot(
        ['Wide.a', 'Wide.b', 'Wide.c', 'Wide.d', 'Short.urgent', 'route']
    )
    model = RoutingDecisionModel({'Wide': 0.1, 'Short': 0.1, 'None': 0.8})
    await Agent(model, output_type=[Wide, Short, None]).run('Hi.')
    assert list(model.requests[0].questions) == snapshot(['route'])


class Area(str, Enum):  # noqa: UP042
    billing = 'billing'
    bug = 'bug'


class Customer(BaseModel):
    area: Area = Field(description='Which part of the product is this about?')


class Ticket(BaseModel):
    """Triage a support ticket."""

    urgent: bool = Field(description='Does this need a reply within the hour?')
    customer: Customer


class PartReply(BaseModel):
    """Reply, and say whether it is urgent."""

    urgent: bool = Field(description='Does this need a reply within the hour?')
    body: str


def assign_with_note(team: Literal['billing', 'technical'], note: str) -> str:
    """Assign the ticket to a team, with a note."""
    return team  # pragma: no cover


def set_urgency_with_note(urgent: bool, note: str) -> str:
    """Set how urgent the ticket is, with a note."""
    return note  # pragma: no cover


@dataclass(frozen=True)
class Cell:
    """One output type and tool set, and the route the model picks, if it is asked to pick one."""

    id: str
    output_type: Any
    expected: Any
    tools: list[Any] = field(default_factory=list[Any])
    pick: str | None = None


# Every kind of route, each one the model can fill (`Ticket`, with a nested model and an `Enum`; `assign`;
# `set_urgency`), can fill partly (`PartReply`, `assign_with_note`, `set_urgency_with_note`) or cannot fill at all
# (`Reply`, `write_note`, `refund`), and the ones with nothing to fill (`escalate`, `None`, `look_up_order`). Each
# cell is the questions of each request the step made and what the step did.
CELLS = [
    # A single output type, alone.
    Cell(
        'Ticket',
        Ticket,
        snapshot(([['urgent', 'customer.area']], "final_result({'urgent': True, 'customer': {'area': 'billing'}})")),
    ),
    Cell(
        'PartReply',
        PartReply,
        snapshot(
            (
                [],
                "UserError: Output field 'body' is not supported by this model",
            )
        ),
    ),
    Cell(
        'Reply',
        Reply,
        snapshot(
            (
                [],
                "UserError: Output field 'body' is not supported by this model",
            )
        ),
    ),
    Cell('assign', assign, snapshot(([['team']], "final_result({'team': 'billing'})"))),
    Cell(
        'write_note',
        write_note,
        snapshot(
            (
                [],
                "UserError: Output field 'note' is not supported by this model",
            )
        ),
    ),
    Cell(
        'escalate',
        escalate,
        snapshot(
            (
                [],
                'UserError: An `output_type` with no fields is not supported by this model; there is nothing to ask the model',
            )
        ),
    ),
    # A single output type beside tools.
    Cell(
        'Ticket + set_urgency: Ticket',
        Ticket,
        snapshot(
            (
                [['Ticket.urgent', 'Ticket.customer.area', 'set_urgency.urgent', 'route']],
                "final_result({'urgent': True, 'customer': {'area': 'billing'}})",
            )
        ),
        [set_urgency],
        'Ticket',
    ),
    Cell(
        'Ticket + set_urgency: set_urgency',
        Ticket,
        snapshot(
            (
                [['Ticket.urgent', 'Ticket.customer.area', 'set_urgency.urgent', 'route']],
                "set_urgency({'urgent': True})",
            )
        ),
        [set_urgency],
        'set_urgency',
    ),
    Cell(
        'Ticket + refund: refund',
        Ticket,
        snapshot(([['Ticket.urgent', 'Ticket.customer.area', 'route']], "hands off 'refund'")),
        [refund],
        'refund',
    ),
    Cell(
        'assign + set_urgency: assign',
        assign,
        snapshot(([['assign.team', 'set_urgency.urgent', 'route']], "final_result({'team': 'billing'})")),
        [set_urgency],
        'assign',
    ),
    Cell(
        'PartReply + set_urgency: PartReply',
        PartReply,
        snapshot(([['set_urgency.urgent', 'route']], "hands off 'PartReply'")),
        [set_urgency],
        'PartReply',
    ),
    Cell(
        'PartReply + set_urgency: set_urgency',
        PartReply,
        snapshot(([['set_urgency.urgent', 'route']], "set_urgency({'urgent': True})")),
        [set_urgency],
        'set_urgency',
    ),
    Cell(
        'Reply + look_up_order: Reply',
        Reply,
        snapshot(([['route']], "hands off 'Reply'")),
        [look_up_order],
        'Reply',
    ),
    Cell(
        'Reply + look_up_order: look_up_order',
        Reply,
        snapshot(([['route']], 'look_up_order({})')),
        [look_up_order],
        'look_up_order',
    ),
    Cell(
        'write_note + set_urgency: write_note',
        write_note,
        snapshot(([['set_urgency.urgent', 'route']], "hands off 'write_note'")),
        [set_urgency],
        'write_note',
    ),
    Cell(
        'write_note + set_urgency: set_urgency',
        write_note,
        snapshot(([['set_urgency.urgent', 'route']], "set_urgency({'urgent': True})")),
        [set_urgency],
        'set_urgency',
    ),
    Cell(
        'Reply + refund',
        Reply,
        snapshot(
            (
                [],
                "UserError: Output field 'body' is not supported by this model",
            )
        ),
        [refund],
    ),
    Cell(
        'PartReply + set_urgency_with_note',
        PartReply,
        snapshot(
            (
                [],
                "UserError: Output field 'body' is not supported by this model",
            )
        ),
        [set_urgency_with_note],
    ),
    # A single output type beside `None` or an output function with nothing to fill.
    Cell(
        'Ticket | None: Ticket',
        [Ticket, None],
        snapshot(
            (
                [['Ticket.urgent', 'Ticket.customer.area', 'route']],
                "final_result_Ticket({'urgent': True, 'customer': {'area': 'billing'}})",
            )
        ),
        pick='Ticket',
    ),
    Cell(
        'Ticket | None: None',
        [Ticket, None],
        snapshot(([['Ticket.urgent', 'Ticket.customer.area', 'route']], "final_result_None({'response': None})")),
        pick='None',
    ),
    Cell('Reply | None: Reply', [Reply, None], snapshot(([['route']], "hands off 'Reply'")), pick='Reply'),
    Cell(
        'Reply | None: None',
        [Reply, None],
        snapshot(([['route']], "final_result_None({'response': None})")),
        pick='None',
    ),
    Cell(
        'PartReply | escalate: PartReply',
        [PartReply, escalate],
        snapshot(([['route']], "hands off 'PartReply'")),
        pick='PartReply',
    ),
    Cell(
        'PartReply | escalate: escalate',
        [PartReply, escalate],
        snapshot(([['route']], 'final_result_escalate({})')),
        pick='escalate',
    ),
    # A union of output types.
    Cell(
        'Ticket | Escalation: Escalation',
        [Ticket, Escalation],
        snapshot(
            (
                [['Ticket.urgent', 'Ticket.customer.area', 'Escalation.security', 'route']],
                "final_result_Escalation({'security': True})",
            )
        ),
        pick='Escalation',
    ),
    Cell(
        'Ticket | Reply: Ticket',
        [Ticket, Reply],
        snapshot(
            (
                [['Ticket.urgent', 'Ticket.customer.area', 'route']],
                "final_result_Ticket({'urgent': True, 'customer': {'area': 'billing'}})",
            )
        ),
        pick='Ticket',
    ),
    Cell(
        'Ticket | Reply: Reply',
        [Ticket, Reply],
        snapshot(([['Ticket.urgent', 'Ticket.customer.area', 'route']], "hands off 'Reply'")),
        pick='Reply',
    ),
    Cell(
        'Ticket | assign_with_note: assign_with_note',
        [Ticket, assign_with_note],
        snapshot(([['Ticket.urgent', 'Ticket.customer.area', 'route']], "hands off 'assign_with_note'")),
        pick='assign_with_note',
    ),
    Cell(
        'Ticket | assign: assign',
        [Ticket, assign],
        snapshot(
            (
                [['Ticket.urgent', 'Ticket.customer.area', 'assign.team', 'route']],
                "final_result_assign({'team': 'billing'})",
            )
        ),
        pick='assign',
    ),
    Cell(
        'PartReply | Reply',
        [PartReply, Reply],
        snapshot(
            (
                [],
                'UserError: None of the output types can be filled by this model, so every answer would be handed off and the request asking which would be wasted',
            )
        ),
    ),
    Cell(
        'PartReply | Reply | None: Reply',
        [PartReply, Reply, None],
        snapshot(([['route']], "hands off 'Reply'")),
        pick='Reply',
    ),
    Cell(
        'PartReply | Reply | None: None',
        [PartReply, Reply, None],
        snapshot(([['route']], "final_result_None({'response': None})")),
        pick='None',
    ),
    Cell(
        'PartReply | Reply + set_urgency: PartReply',
        [PartReply, Reply],
        snapshot(([['set_urgency.urgent', 'route']], "hands off 'PartReply'")),
        [set_urgency],
        'PartReply',
    ),
    Cell(
        'PartReply | Reply + set_urgency: set_urgency',
        [PartReply, Reply],
        snapshot(([['set_urgency.urgent', 'route']], "set_urgency({'urgent': True})")),
        [set_urgency],
        'set_urgency',
    ),
    Cell(
        'PartReply | Reply + refund',
        [PartReply, Reply],
        snapshot(
            (
                [],
                'UserError: None of the output types can be filled by this model, so every answer would be handed off and the request asking which would be wasted',
            )
        ),
        [refund],
    ),
    Cell(
        'Ticket | Escalation + refund: refund',
        [Ticket, Escalation],
        snapshot(([['Ticket.urgent', 'Ticket.customer.area', 'Escalation.security', 'route']], "hands off 'refund'")),
        [refund],
        'refund',
    ),
    # Only routes with nothing to fill.
    Cell(
        'escalate | None: escalate',
        [escalate, None],
        snapshot(([['route']], 'final_result_escalate({})')),
        pick='escalate',
    ),
    Cell(
        'escalate + set_urgency: set_urgency',
        escalate,
        snapshot(([['set_urgency.urgent', 'route']], "set_urgency({'urgent': True})")),
        [set_urgency],
        'set_urgency',
    ),
]


@pytest.mark.parametrize('cell', [pytest.param(cell, id=cell.id) for cell in CELLS])
async def test_the_route_matrix(allow_model_requests: None, cell: Cell):
    """What each combination of routes asks, and what each pick does.

    A route the model cannot fill is still offered, and picking it hands the step off; the agent is refused
    before any request only when no route on offer could be taken without a hand-off. A unit test, because the
    claim is about what is asked across dozens of combinations, which the TypeSafe tests cover by example.
    """
    model = RoutingDecisionModel(defaultdict(float, {cell.pick: 0.9} if cell.pick else {}))
    agent = Agent(model, output_type=cell.output_type, tools=cell.tools, instructions='Handle the ticket.')
    try:
        async with agent.iter('I was charged twice for my order.') as run:
            prompt_node = run.next_node
            assert Agent.is_user_prompt_node(prompt_node)
            request_node = await run.next(prompt_node)
            assert Agent.is_model_request_node(request_node)
            tools_node = await run.next(request_node)
        assert Agent.is_call_tools_node(tools_node)
        [call] = tools_node.model_response.parts
        assert isinstance(call, ToolCallPart)
        outcome = f'{call.tool_name}({call.args})'
    except UnfillableRoute as e:
        outcome = f'hands off {e.route!r}'
    except UserError as e:
        outcome = f'UserError: {str(e).split(". ")[0]}'
    assert ([list(request.questions) for request in model.requests], outcome) == cell.expected


async def test_an_output_type_the_model_cannot_fill_is_left_to_the_model_behind_it(allow_model_requests: None):
    """Beside a tool, an output type the model cannot fill is a route, where alone it would be refused.

    The model picks the tool, and once it has returned the output type is the one route left. It is taken without
    a route question, like the last tool left, and cannot be filled, so it is handed off without a request.
    """
    decision_model = RoutingDecisionModel({'Reply': 0.1, 'look_up_order': 0.9})
    with pytest.raises(UnfillableRoute) as exc_info:
        await Agent(decision_model, output_type=Reply, tools=[look_up_order]).run('Where is my order?')
    assert (exc_info.value.route, exc_info.value.probability) == ('Reply', 1.0)
    assert [list(request.questions) for request in decision_model.requests] == [['route']]

    decision_model = RoutingDecisionModel({'Reply': 0.1, 'look_up_order': 0.9})
    agent = Agent(FallbackModel(decision_model, TestModel(call_tools=[])), output_type=Reply, tools=[look_up_order])
    result = await agent.run('Where is my order?')

    assert result.output == Reply(body='a')
    assert [
        (response.model_name, [part.tool_name for part in response.parts if isinstance(part, ToolCallPart)])
        for response in result.all_messages()
        if isinstance(response, ModelResponse)
    ] == snapshot([('in-memory-decisions', ['look_up_order']), ('test', ['final_result'])])


async def test_unfillable_output_types_left_after_the_tools_return_are_still_asked_about(allow_model_requests: None):
    """Once the tool has returned, every route left hands off, but with several of them the model is still asked
    which: the answer names the route the hand-off reports, and there is no one route to name without it."""
    decision_model = RoutingDecisionModel({'PartReply': 0.3, 'Reply': 0.6, 'look_up_order': 0.9})
    with pytest.raises(UnfillableRoute) as exc_info:
        await Agent(decision_model, output_type=[PartReply, Reply], tools=[look_up_order]).run('Where is my order?')

    assert (exc_info.value.route, exc_info.value.probability) == ('Reply', 0.6)
    assert [list(request.questions) for request in decision_model.requests] == [['route'], ['route']]
    assert list(route_question(decision_model).criteria) == ['PartReply', 'Reply', 'look_up_order']


class UnavailableDecisionModel(InMemoryDecisionModel):
    async def decide(self, request: DecisionRequest, model_settings: DecisionModelSettings) -> DecisionResponse:
        raise ModelAPIError(self.model_name, 'The backend is down.')


async def test_a_fallback_on_decision_hand_offs_takes_only_those(allow_model_requests: None):
    """`fallback_on=DecisionHandOff` hands the language model the steps the decision model hands off, and nothing
    else: an error from the decision model's backend fails the run rather than quietly costing a language model call."""

    async def run(decision_model: InMemoryDecisionModel, settings: DecisionModelSettings | None = None) -> str | None:
        model = FallbackModel(decision_model, TestModel(call_tools=[]), fallback_on=DecisionHandOff)
        agent = Agent(model, output_type=Triage, tools=[look_up_order, refund])
        result = await agent.run('Where is my order?', model_settings=settings)
        return result.response.model_name

    # The model picks a tool it cannot fill: `UnfillableRoute`.
    assert await run(RoutingDecisionModel({'Triage': 0.1, 'look_up_order': 0.1, 'refund': 0.8})) == 'test'
    # The model is unsure of its pick: `UnsureRoute`.
    unsure = RoutingDecisionModel({'Triage': 0.3, 'look_up_order': 0.5, 'refund': 0.2})
    assert await run(unsure, DecisionModelSettings(decision_route_threshold=0.7)) == 'test'
    # The backend fails: not a hand-off, so it is not handed on.
    with pytest.raises(ModelAPIError, match='The backend is down') as exc_info:
        await run(UnavailableDecisionModel())
    assert not isinstance(exc_info.value, DecisionHandOff)


def deferred_capabilities() -> list[Capability[object]]:
    refunds = Capability[object](
        id='refunds',
        description='Use for refund eligibility or status.',
        instructions='Confirm the order ID first.',
        defer_loading=True,
    )

    @refunds.tool_plain
    def refund_status() -> str:
        """Look up the status of the customer's refund."""
        return 'Refund issued on 2026-05-01.'

    shipping = Capability[object](id='shipping', description='Use for where an order is.', defer_loading=True)
    return [refunds, shipping]


async def test_a_deferred_capability_is_a_route_of_its_own(allow_model_requests: None):
    """Each capability `load_capability` can load is offered as a route, described by its description, and picking
    one loads it without a hand-off. The catalog listing them is left out of the framing every question carries.

    Not a VCR test: the route distribution is set here, so the run takes every route in turn, and the requests are
    inspected as the decision model builds them. The TypeSafe test records the same exchange against Jev.
    """
    model = RoutingDecisionModel({'Triage': 0.1, 'refunds': 0.8, 'shipping': 0.05, 'refund_status': 0.9})
    agent = Agent(
        model, output_type=Triage, instructions='You triage support tickets.', capabilities=deferred_capabilities()
    )
    result = await agent.run('Has my refund gone through?')

    assert [
        (part.tool_name, part.args)
        for message in result.all_messages()
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ToolCallPart)
    ] == snapshot(
        [
            ('load_capability', {'id': 'refunds'}),
            ('refund_status', {}),
            ('final_result', {'urgent': True, 'action': 'review'}),
        ]
    )
    # The conversation a native backend takes is the run's history, which the state above was built from.
    assert replace(model.requests[0], messages=[]) == snapshot(
        DecisionRequest(
            state='Has my refund gone through?',
            questions={
                'Triage.urgent': NoulQuestion(
                    instructions={
                        'field': 'urgent',
                        'premise': "If the user's request calls for Triage: Triage a support ticket.",
                        'question': 'Does this need an immediate response?',
                        'background': 'You triage support tickets.',
                    }
                ),
                'Triage.action': ChoiceQuestion(
                    criteria={'approve': None, 'review': None},
                    instructions={
                        'field': 'action',
                        'premise': "If the user's request calls for Triage: Triage a support ticket.",
                        'question': 'What should happen next?',
                        'background': 'You triage support tickets.',
                    },
                ),
                'route': ChoiceQuestion(
                    criteria={
                        'Triage': 'Triage a support ticket.',
                        'refunds': 'Use for refund eligibility or status.',
                        'shipping': 'Use for where an order is.',
                    },
                    instructions={
                        'question': 'Which of these does this call for?',
                        'background': 'You triage support tickets.',
                    },
                ),
            },
        )
    )
    # A loaded capability is not offered again, and loading one does not withhold the others.
    assert [list(route_question.criteria) for route_question in route_questions(model)] == snapshot(
        [['Triage', 'refunds', 'shipping'], ['Triage', 'shipping', 'refund_status'], ['Triage', 'shipping']]
    )


def route_questions(model: InMemoryDecisionModel) -> list[ChoiceQuestion]:
    questions: list[ChoiceQuestion] = []
    for request in model.requests:
        question = request.questions['route']
        assert isinstance(question, ChoiceQuestion)
        questions.append(question)
    return questions


async def test_a_capability_route_label_collision_renames_the_capability(allow_model_requests: None):
    """A capability goes by its id, unless a tool already has that name; one with no description says nothing.

    Not a VCR test: the collision is between names this test chooses, and the label is decided before any request.
    """
    model = RoutingDecisionModel({'Triage': 0.1, 'refund (capability)': 0.8, 'refund': 0.0})
    agent = Agent(
        model, output_type=Triage, tools=[refund], capabilities=[Capability[object](id='refund', defer_loading=True)]
    )
    result = await agent.run('Refund me.')

    first = result.all_messages()[1]
    assert isinstance(first, ModelResponse)
    assert [(part.tool_name, part.args) for part in first.parts if isinstance(part, ToolCallPart)] == [
        ('load_capability', {'id': 'refund'})
    ]
    assert route_question(model).criteria == snapshot(
        {
            'Triage': 'Triage a support ticket.',
            'refund (capability)': None,
            'refund': 'Return a payment to the customer.',
        }
    )


async def test_a_lowered_capability_route_leaves_its_description_out(allow_model_requests: None):
    """A capability below `'operator'` is still a route, but its description, which a lower authority wrote, is not.

    Not a VCR test: the route question is built before any request, so its criteria are what this test checks.
    """
    refunds, shipping = deferred_capabilities()
    model = RoutingDecisionModel({'Triage': 0.9, 'refunds': 0.05, 'shipping': 0.05})
    agent = Agent(model, output_type=Triage, capabilities=[refunds.with_authority('none'), shipping])
    await agent.run('Has my refund gone through?')

    assert route_question(model).criteria == snapshot(
        {'Triage': 'Triage a support ticket.', 'refunds': None, 'shipping': 'Use for where an order is.'}
    )


async def test_a_load_capability_tool_without_its_catalog_hands_off(allow_model_requests: None):
    """Without a catalog of what it can load, `load_capability` is offered as it is, and its free-form `id` hands off.

    Not a VCR test: an agent run always sends the catalog with the loader, so the request is built by hand.
    """
    load_capability = ToolDefinition(
        name='load_capability',
        parameters_json_schema={'type': 'object', 'properties': {'id': {'type': 'string'}}, 'required': ['id']},
        tool_kind='capability-load',
    )
    model = RoutingDecisionModel({'load_capability': 0.9, 'look_up_order': 0.1})
    with pytest.raises(UnfillableRoute) as exc_info:
        await model.request(
            [ModelRequest(parts=[UserPromptPart('Load something.')])],
            None,
            ModelRequestParameters(
                function_tools=[load_capability, ToolDefinition(name='look_up_order')], allow_text_output=False
            ),
        )
    assert exc_info.value.route == 'load_capability'


async def test_a_lone_capability_is_loaded_without_a_question(allow_model_requests: None):
    """With no output type and one capability to load, loading it is the only route, taken without a request.

    An active capability is in the catalog but isn't a route.

    Not a VCR test: the point is that no request is made, and an agent run always has an output route beside it.
    """
    load_capability = ToolDefinition(
        name='load_capability',
        parameters_json_schema={'type': 'object', 'properties': {'id': {'type': 'string'}}, 'required': ['id']},
        tool_kind='capability-load',
    )
    model = InMemoryDecisionModel()
    response = await model.request(
        [ModelRequest(parts=[UserPromptPart('Has my refund gone through?')])],
        None,
        ModelRequestParameters(
            function_tools=[load_capability],
            allow_text_output=False,
            deferred_capabilities=[
                DeferredCapabilityEntry(id='refunds', description='Use for refund eligibility or status.'),
                DeferredCapabilityEntry(id='shipping', description='Use for where an order is.', active=True),
            ],
        ),
    )

    assert [(part.tool_name, part.args) for part in response.parts if isinstance(part, ToolCallPart)] == [
        ('load_capability', {'id': 'refunds'})
    ]
    assert model.requests == []


async def test_a_capability_loaded_from_code_is_not_offered_again(allow_model_requests: None):
    """A capability a tool loaded with `ctx.load_capability()` is active, so it isn't a route on the next step.

    The model sees only its instructions, not the record of the load, and picking it would only be refused.

    Not a VCR test: the route distribution makes the model prefer the capability, so a route offered again would be
    taken, which a recorded Jev answer can't be steered to do.
    """
    model = RoutingDecisionModel(
        {'Triage': 0.5, 'refunds': 0.9, 'shipping': 0.05, 'prepare': 0.95, 'refund_status': 0.1}
    )
    agent = Agent(model, output_type=Triage, capabilities=deferred_capabilities())

    @agent.tool
    def prepare(ctx: RunContext[object]) -> str:
        """Prepare the ticket."""
        ctx.load_capability('refunds')
        return 'Prepared.'

    result = await agent.run('Has my refund gone through?')

    assert result.output == Triage(urgent=True, action='review')
    assert [list(question.criteria) for question in route_questions(model)] == snapshot(
        [['Triage', 'refunds', 'shipping', 'prepare'], ['Triage', 'shipping', 'refund_status']]
    )


async def test_a_capability_keyed_like_the_catalog_keeps_its_instructions(allow_model_requests: None):
    """Without on-demand capabilities there is no catalog, so a capability with the catalog's id keeps its framing.

    Not a VCR test: what's checked is the framing the decision model builds, which doesn't depend on the backend.
    """
    model = RoutingDecisionModel({'Triage': 0.9, 'look_up_order': 0.1})
    capability = Capability[object](id='deferred_capabilities', instructions=lambda: 'Escalate angry customers.')
    agent = Agent(model, output_type=Triage, tools=[look_up_order], capabilities=[capability])
    await agent.run('Where is my order?')

    assert route_question(model).instructions == snapshot(
        {'question': 'Which of these does this call for?', 'background': 'Escalate angry customers.'}
    )


async def test_a_capability_added_between_runs_is_a_route_and_the_catalog_change_stays_out(
    allow_model_requests: None,
):
    """A capability added on a later run of the conversation is offered as a route at once.

    A language model gets the grown catalog as an appended change; the decision model's history leaves that out,
    like the catalog in its framing.

    Not a VCR test: what's checked is the state the decision model builds from history, which doesn't depend on
    the backend's answer.
    """
    refunds, shipping = deferred_capabilities()
    model = RoutingDecisionModel({'Triage': 0.9, 'refunds': 0.1, 'shipping': 0.05})
    agent = Agent(model, output_type=Triage, instructions='You triage support tickets.', capabilities=[refunds])
    first = await agent.run('Has my refund gone through?')
    second = await agent.run('And where is my order?', message_history=first.all_messages(), capabilities=[shipping])

    assert any(
        isinstance(part, InstructionDeltaPart) and str(part.id) == 'capability:deferred_capabilities'
        for message in second.new_messages()
        for part in message.parts
    )
    assert list(route_questions(model)[-1].criteria) == snapshot(['Triage', 'refunds', 'shipping'])
    assert model.requests[-1].state == snapshot(
        {
            'history': [
                {'user': 'Has my refund gone through?'},
                {'tool_call': {'name': 'final_result', 'args': {'urgent': True, 'action': 'review'}}},
                {'tool_return': {'name': 'final_result', 'content': 'Final result processed.'}},
            ],
            'text': 'And where is my order?',
        }
    )


async def test_percent_encoded_refs_to_defs_resolve(allow_model_requests: None):
    """A `$ref` that percent-encodes a `$defs` name (RFC 6901 section 6) resolves, and a name written as is wins.

    Not a VCR test: Pydantic never renders such a name, and what's checked is the questions built from the schema,
    which don't depend on the backend's answer.
    """
    schema = {
        '$ref': '#/$defs/support%20ticket',
        '$defs': {
            'support ticket': {
                'type': 'object',
                'properties': {
                    'sender': {'$ref': '#/$defs/a%20person'},
                    'colour': {'$ref': '#/$defs/a%20colour', 'description': 'Which colour?'},
                    'literal': {'$ref': '#/$defs/as%20written'},
                },
                'required': ['sender', 'colour', 'literal'],
            },
            'a person': {
                'type': 'object',
                'description': 'Who wrote in.',
                'properties': {'vip': {'type': 'boolean', 'description': 'Are they a VIP?'}},
                'required': ['vip'],
            },
            'a colour': {'type': 'string', 'enum': ['red', 'blue'], 'description': 'The colour of the product.'},
            'as%20written': {'type': 'boolean', 'description': 'The name as written.'},
            'as written': {'type': 'boolean', 'description': 'The decoded name.'},
        },
    }
    model = InMemoryDecisionModel()
    # Named `review`, the route `InMemoryDecisionModel` picks.
    toolset = ExternalToolset([ToolDefinition(name='review', parameters_json_schema=schema)])
    agent = Agent(model, output_type=[bool, DeferredToolRequests], toolsets=[toolset], instructions='Triage.')

    await agent.run('My red kettle broke.')

    assert [request.questions for request in model.requests][-1] == snapshot(
        {
            'output.response': NoulQuestion(
                instructions={'premise': "If the user's request calls for output.", 'question': 'Triage.'}
            ),
            'review.sender.vip': NoulQuestion(
                instructions={
                    'field': 'sender.vip',
                    'premise': "If the user's request calls for review.",
                    'context': ['a person: Who wrote in.'],
                    'question': 'Are they a VIP?',
                    'background': 'Triage.',
                }
            ),
            'review.colour': ChoiceQuestion(
                criteria={'red': None, 'blue': None},
                instructions={
                    'field': 'colour',
                    'premise': "If the user's request calls for review.",
                    'context': ['a colour: The colour of the product.'],
                    'question': 'Which colour?',
                    'background': 'Triage.',
                },
            ),
            'review.literal': NoulQuestion(
                instructions={
                    'field': 'literal',
                    'premise': "If the user's request calls for review.",
                    'question': 'The name as written.',
                    'background': 'Triage.',
                }
            ),
            'route': ChoiceQuestion(
                criteria={'output': 'Triage.', 'review': None},
                instructions={'question': 'Which of these does this call for?', 'background': 'Triage.'},
            ),
        }
    )


async def test_refs_that_name_defs_as_written_resolve(allow_model_requests: None):
    """A `$defs` name the `$ref` spells as is resolves, though the `$ref` is not a valid JSON pointer to it.

    A title-less definition is named by what follows the last `/`. Not a VCR test, as above.
    """
    schema = {
        'type': 'object',
        'properties': {
            'sender': {'$ref': '#/$defs/a~1b'},
            'colour': {'$ref': '#/$defs/shop/colour', 'description': 'Which colour?'},
        },
        'required': ['sender', 'colour'],
        '$defs': {
            'a~1b': {
                'type': 'object',
                'description': 'Who wrote in.',
                'properties': {'vip': {'type': 'boolean', 'description': 'Are they a VIP?'}},
                'required': ['vip'],
            },
            'a/b': {'type': 'string'},
            'shop/colour': {'type': 'string', 'enum': ['red', 'blue'], 'description': 'The colour of the product.'},
        },
    }
    model = InMemoryDecisionModel()
    toolset = ExternalToolset([ToolDefinition(name='review', parameters_json_schema=schema)])
    agent = Agent(model, output_type=[bool, DeferredToolRequests], toolsets=[toolset], instructions='Triage.')

    await agent.run('My red kettle broke.')

    questions = model.requests[-1].questions
    assert [questions[name].instructions for name in ('review.sender.vip', 'review.colour')] == snapshot(
        [
            {
                'field': 'sender.vip',
                'premise': "If the user's request calls for review.",
                'context': ['a~1b: Who wrote in.'],
                'question': 'Are they a VIP?',
                'background': 'Triage.',
            },
            {
                'field': 'colour',
                'premise': "If the user's request calls for review.",
                'context': ['colour: The colour of the product.'],
                'question': 'Which colour?',
                'background': 'Triage.',
            },
        ]
    )
