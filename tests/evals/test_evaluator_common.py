from __future__ import annotations as _annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from enum import Enum, IntEnum, StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import pytest
from pydantic import AliasChoices, AliasPath, BaseModel, Field, RootModel, computed_field, model_serializer
from pydantic.dataclasses import dataclass as pydantic_dataclass
from pydantic_core import PydanticSerializationError, to_jsonable_python
from pytest_mock import MockerFixture
from typing_extensions import TypedDict

from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, UserContent, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.settings import ModelSettings

from .._inline_snapshot import snapshot
from ..conftest import try_import

with try_import() as imports_successful:
    from pydantic_evals import Case, Dataset
    from pydantic_evals.evaluators import EvaluationReason, EvaluatorContext, llm_as_a_judge
    from pydantic_evals.evaluators.common import (
        DEFAULT_EVALUATORS,
        Contains,
        Equals,
        EqualsExpected,
        GEval,
        HasMatchingSpan,
        IsInstance,
        LLMJudge,
        MaxDuration,
        OutputConfig,
        StructuredJudge,
    )
    from pydantic_evals.evaluators.llm_as_a_judge import (
        _GEvalResult,  # pyright: ignore[reportPrivateUsage]
        _GradingResult,  # pyright: ignore[reportPrivateUsage]
        judge_output,
        judge_questions,
    )
    from pydantic_evals.otel._errors import SpanTreeRecordingError
    from pydantic_evals.otel.span_tree import SpanQuery

with try_import() as logfire_import_successful:
    import logfire
    from logfire.testing import CaptureLogfire

    from pydantic_evals.otel._context_in_memory_span_exporter import context_subtree

pytestmark = [pytest.mark.skipif(not imports_successful(), reason='pydantic-evals not installed')]

needs_logfire = pytest.mark.skipif(not logfire_import_successful(), reason='logfire not installed')


if TYPE_CHECKING or imports_successful():

    class MockContext(EvaluatorContext[Any, Any, Any]):
        def __init__(self, output: Any = None, expected_output: Any = None, inputs: Any = None, duration: float = 0.0):
            self.output = output
            self.expected_output = expected_output
            self.inputs = inputs
            self.duration = duration
else:
    MockContext = object  # pragma: lax no cover


async def test_equals():
    """Test Equals evaluator."""
    evaluator = Equals(value=42)

    # Test equal values
    assert evaluator.evaluate(MockContext(output=42)) is True

    # Test unequal values
    assert evaluator.evaluate(MockContext(output=43)) is False


async def test_equals_expected():
    """Test EqualsExpected evaluator."""
    evaluator = EqualsExpected()

    # Test with matching output and expected output
    assert evaluator.evaluate(MockContext(output=42, expected_output=42)) is True

    # Test with non-matching output and expected output
    assert evaluator.evaluate(MockContext(output=42, expected_output=43)) is False

    # Test with no expected output
    assert evaluator.evaluate(MockContext(output=42, expected_output=None)) == {}


async def test_contains_string():
    """Test Contains evaluator with strings."""
    evaluator = Contains(value='test')

    # Test string containment
    assert evaluator.evaluate(MockContext(output='this is a test')).value is True

    # Test string non-containment
    assert evaluator.evaluate(MockContext(output='no match')) == snapshot(
        EvaluationReason(value=False, reason="Output string 'no match' does not contain expected string 'test'")
    )

    # Test case sensitivity
    evaluator_case_insensitive = Contains(value='TEST', case_sensitive=False)
    assert evaluator_case_insensitive.evaluate(MockContext(output='this is a test')) == snapshot(
        EvaluationReason(value=True)
    )


async def test_contains_dict():
    """Test Contains evaluator with dictionaries."""
    evaluator = Contains(value={'key': 'value'})

    # Test dictionary containment
    assert evaluator.evaluate(MockContext(output={'key': 'value', 'extra': 'data'})) == snapshot(
        EvaluationReason(value=True)
    )

    # Test dictionary key missing
    assert evaluator.evaluate(MockContext(output={'different': 'value'})) == snapshot(
        EvaluationReason(value=False, reason="Output does not contain expected key 'key'")
    )

    # Test dictionary value mismatch
    assert evaluator.evaluate(MockContext(output={'key': 'different'})) == snapshot(
        EvaluationReason(
            value=False,
            reason="Output has different value for key 'key': 'different' != 'value'",
        )
    )

    # Test non-dict value in dict
    evaluator_single = Contains(value='key')
    assert evaluator_single.evaluate(MockContext(output={'key': 'value'})) == snapshot(EvaluationReason(value=True))


async def test_contains_basemodel():
    """Test Contains evaluator with Pydantic BaseModel."""

    class MockModel(BaseModel):
        key: str | None = None
        extra: str | None = None

    evaluator = Contains(value={'key': 'value'})

    # Test model containment
    assert evaluator.evaluate(MockContext(output=MockModel(key='value', extra='data'))) == snapshot(
        EvaluationReason(value=True)
    )

    # Test model key missing
    assert evaluator.evaluate(MockContext(output=MockModel(extra='data'))) == snapshot(
        EvaluationReason(value=False, reason="Output has different value for key 'key': None != 'value'")
    )

    # Test model value mismatch
    assert evaluator.evaluate(MockContext(output=MockModel(key='different'))) == snapshot(
        EvaluationReason(
            value=False,
            reason="Output has different value for key 'key': 'different' != 'value'",
        )
    )


async def test_contains_dataclass():
    """Test Contains evaluator with dataclasses."""

    @dataclass
    class MockDataClass:
        key: str | None = None
        extra: str | None = None

    evaluator = Contains(value={'key': 'value'})

    # Test dataclass containment
    assert evaluator.evaluate(MockContext(output=MockDataClass(key='value', extra='data'))) == snapshot(
        EvaluationReason(value=True)
    )

    # Test dataclass key missing
    assert evaluator.evaluate(MockContext(output=MockDataClass(extra='data'))) == snapshot(
        EvaluationReason(value=False, reason="Output has different value for key 'key': None != 'value'")
    )

    # Test dataclass value mismatch
    assert evaluator.evaluate(MockContext(output=MockDataClass(key='different'))) == snapshot(
        EvaluationReason(
            value=False,
            reason="Output has different value for key 'key': 'different' != 'value'",
        )
    )


async def test_contains_list():
    """Test Contains evaluator with lists."""
    evaluator = Contains(value=42)

    # Test list containment
    assert evaluator.evaluate(MockContext(output=[1, 42, 3])) == snapshot(EvaluationReason(value=True))

    # Test list non-containment
    assert evaluator.evaluate(MockContext(output=[1, 2, 3])) == snapshot(
        EvaluationReason(value=False, reason='Output [1, 2, 3] does not contain provided value')
    )


async def test_contains_as_strings():
    """Test Contains evaluator with as_strings=True."""
    evaluator = Contains(value=42, as_strings=True)

    # Test string conversion
    assert evaluator.evaluate(MockContext(output='The answer is 42')).value is True

    # Test string conversion with non-string types
    assert evaluator.evaluate(MockContext(output=[1, 42, 3])).value is True


async def test_contains_invalid_type():
    """Test Contains evaluator with invalid types."""
    evaluator = Contains(value=42)

    # Test with unhashable type
    class Unhashable:
        __hash__ = None  # pyright: ignore[reportAssignmentType]

    result = evaluator.evaluate(MockContext(output=Unhashable()))
    assert result.value is False
    assert result.reason and result.reason.startswith("Containment check failed: argument of type 'Unhashable'")


async def test_is_instance():
    """Test IsInstance evaluator."""
    evaluator = IsInstance(type_name='str')

    # Test matching type
    assert evaluator.evaluate(MockContext(output='test')).value is True

    # Test non-matching type
    result = evaluator.evaluate(MockContext(output=42))
    assert result.value is False
    assert result.reason == 'output is of type int'

    # Test with class having different qualname
    class OuterClass:
        class InnerClass:
            pass

    evaluator = IsInstance(type_name='InnerClass')
    result = evaluator.evaluate(MockContext(output=OuterClass.InnerClass()))
    assert result.value is True


async def test_max_duration():
    """Test MaxDuration evaluator."""
    # Test with float seconds
    evaluator = MaxDuration(seconds=1.0)
    assert evaluator.evaluate(MockContext(duration=0.5)) is True
    assert evaluator.evaluate(MockContext(duration=1.5)) is False

    # Test with timedelta
    evaluator = MaxDuration(seconds=timedelta(seconds=1))
    assert evaluator.evaluate(MockContext(duration=0.5)) is True
    assert evaluator.evaluate(MockContext(duration=1.5)) is False


async def test_llm_judge_evaluator(mocker: MockerFixture):
    """Test LLMJudge evaluator."""
    # Create a mock GradingOutput
    mock_grading_output = mocker.MagicMock()
    mock_grading_output.score = 1.0
    mock_grading_output.pass_ = True
    mock_grading_output.reason = 'Test passed'

    # Mock the judge_output function
    mock_judge_output = mocker.patch('pydantic_evals.evaluators.llm_as_a_judge._judge_output')
    mock_judge_output.return_value = mock_grading_output

    # Mock the judge_input_output function
    mock_judge_input_output = mocker.patch('pydantic_evals.evaluators.llm_as_a_judge._judge_input_output')
    mock_judge_input_output.return_value = mock_grading_output

    # Mock the judge_input_output_expected function
    mock_judge_input_output_expected = mocker.patch(
        'pydantic_evals.evaluators.llm_as_a_judge._judge_input_output_expected'
    )
    mock_judge_input_output_expected.return_value = mock_grading_output

    # Mock the judge_output_expected function
    mock_judge_output_expected = mocker.patch('pydantic_evals.evaluators.llm_as_a_judge._judge_output_expected')
    mock_judge_output_expected.return_value = mock_grading_output

    ctx = EvaluatorContext(
        name='test',
        inputs={'prompt': 'Hello'},
        metadata=None,
        expected_output='Hello',
        output='Hello world',
        duration=0.0,
        _span_tree=SpanTreeRecordingError('spans were not recorded'),
        attributes={},
        metrics={},
    )

    # Test without input
    evaluator = LLMJudge(rubric='Content contains a greeting')
    assert to_jsonable_python(await evaluator.evaluate(ctx)) == snapshot(
        {'LLMJudge': {'value': True, 'reason': 'Test passed'}}
    )

    mock_judge_output.assert_called_once_with(
        'Hello world', 'Content contains a greeting', None, None, allow_reasonless=True
    )

    # Test with input
    evaluator = LLMJudge(rubric='Output contains input', include_input=True, model='openai:gpt-4o')
    assert to_jsonable_python(await evaluator.evaluate(ctx)) == snapshot(
        {'LLMJudge': {'value': True, 'reason': 'Test passed'}}
    )

    mock_judge_input_output.assert_called_once_with(
        {'prompt': 'Hello'},
        'Hello world',
        'Output contains input',
        'openai:gpt-4o',
        None,
        allow_reasonless=True,
    )

    # Test with input and expected output
    evaluator = LLMJudge(
        rubric='Output contains input', include_input=True, include_expected_output=True, model='openai:gpt-4o'
    )
    assert to_jsonable_python(await evaluator.evaluate(ctx)) == snapshot(
        {'LLMJudge': {'value': True, 'reason': 'Test passed'}}
    )

    mock_judge_input_output_expected.assert_called_once_with(
        {'prompt': 'Hello'},
        'Hello world',
        'Hello',
        'Output contains input',
        'openai:gpt-4o',
        None,
        allow_reasonless=True,
    )

    # Test with output and expected output
    evaluator = LLMJudge(
        rubric='Output contains input', include_input=False, include_expected_output=True, model='openai:gpt-4o'
    )
    assert to_jsonable_python(await evaluator.evaluate(ctx)) == snapshot(
        {'LLMJudge': {'value': True, 'reason': 'Test passed'}}
    )

    mock_judge_output_expected.assert_called_once_with(
        'Hello world',
        'Hello',
        'Output contains input',
        'openai:gpt-4o',
        None,
        allow_reasonless=True,
    )
    # Test with failing result
    mock_grading_output.score = 0.0
    mock_grading_output.pass_ = False
    mock_grading_output.reason = 'Test failed'
    assert to_jsonable_python(await evaluator.evaluate(ctx)) == snapshot(
        {'LLMJudge': {'value': False, 'reason': 'Test failed'}}
    )

    # Test with overridden configs
    evaluator = LLMJudge(rubric='Mock rubric', assertion=False)
    assert to_jsonable_python(await evaluator.evaluate(ctx)) == snapshot({})

    evaluator = LLMJudge(
        rubric='Mock rubric',
        score=OutputConfig(evaluation_name='my_score', include_reason=True),
        assertion=OutputConfig(evaluation_name='my_assertion'),
    )
    assert to_jsonable_python(await evaluator.evaluate(ctx)) == snapshot(
        {'my_assertion': False, 'my_score': {'reason': 'Test failed', 'value': 0.0}}
    )


async def test_llm_judge_omits_an_unavailable_reason(mocker: MockerFixture):
    mocker.patch(
        'pydantic_evals.evaluators.llm_as_a_judge._judge_output',
        return_value=_GradingResult(reason=None, pass_=True, score=1.0),
    )
    evaluator = LLMJudge(rubric='Content contains a greeting')

    assert to_jsonable_python(await evaluator.evaluate(MockContext(output='Hello'))) == snapshot({'LLMJudge': True})


def scoring_judge_model(score: float, *, as_tool_call: bool) -> FunctionModel:
    """A judge that passes the output with `score`, as a tool call or as JSON text.

    The tests that use it are not VCR tests: an out-of-range or NaN score is a malformed judge answer that a
    recording of a real judge would not reliably reproduce, and they pin how `LLMJudge` handles exactly that answer.
    """
    payload = {'reason': 'r', 'pass': True, 'score': score}

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if as_tool_call:
            assert info.output_tools
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, payload)])
        return ModelResponse(parts=[TextPart(json.dumps(payload))])

    return FunctionModel(respond)


@pytest.mark.parametrize('as_tool_call', [True, False], ids=['tool', 'text'])
@pytest.mark.parametrize('score', [0.0, 0.5, 1.0])
async def test_llm_judge_records_a_score_within_range(score: float, as_tool_call: bool):
    evaluator = LLMJudge(
        rubric='Is it safe?',
        model=scoring_judge_model(score, as_tool_call=as_tool_call),
        score=OutputConfig(evaluation_name='score'),
        assertion=OutputConfig(evaluation_name='pass'),
    )

    result = to_jsonable_python(await evaluator.evaluate(MockContext(output='ok', inputs='x')))

    assert result == {'score': score, 'pass': True}


@pytest.mark.parametrize('as_tool_call', [True, False], ids=['tool', 'text'])
@pytest.mark.parametrize('score', [7.5, -3.0])
async def test_llm_judge_rejects_a_score_outside_range(score: float, as_tool_call: bool):
    evaluator = LLMJudge(
        rubric='Is it safe?',
        model=scoring_judge_model(score, as_tool_call=as_tool_call),
        score=OutputConfig(evaluation_name='score'),
    )

    with pytest.raises(ValueError, match=re.escape(f'Judge returned score {score}, outside the 0.0 to 1.0 range')):
        await evaluator.evaluate(MockContext(output='ok', inputs='x'))


async def test_llm_judge_nan_score_stays_an_evaluator_failure_from_the_scalar_validation():
    dataset = Dataset(
        name='nan',
        cases=[Case(name='c', inputs='x')],
        evaluators=[
            LLMJudge(
                rubric='Is it safe?',
                model=scoring_judge_model(float('nan'), as_tool_call=True),
                score=OutputConfig(evaluation_name='score'),
            )
        ],
    )

    async def task(inputs: str) -> str:
        return 'ok'

    report = await dataset.evaluate(task, progress=False)

    (failure,) = report.cases[0].evaluator_failures
    assert failure.error_type == 'ValueError'
    assert 'outside the 0.0 to 1.0 range' not in failure.error_message


@pytest.mark.parametrize('as_tool_call', [True, False], ids=['tool', 'text'])
async def test_llm_judge_assertion_only_keeps_the_verdict_when_the_unused_score_is_out_of_range(as_tool_call: bool):
    evaluator = LLMJudge(rubric='Is it safe?', model=scoring_judge_model(7.5, as_tool_call=as_tool_call))

    result = to_jsonable_python(await evaluator.evaluate(MockContext(output='ok', inputs='x')))

    assert result == {'LLMJudge': {'value': True, 'reason': 'r'}}


@pytest.mark.parametrize('as_tool_call', [True, False], ids=['tool', 'text'])
async def test_judge_output_returns_an_out_of_range_score_unchanged(as_tool_call: bool):
    grading = await judge_output('ok', 'Is it safe?', model=scoring_judge_model(7.5, as_tool_call=as_tool_call))

    assert grading.score == 7.5


async def test_llm_judge_evaluator_with_model_settings(mocker: MockerFixture):
    """Test LLMJudge evaluator with specific model_settings."""
    mock_grading_output = mocker.MagicMock()
    mock_grading_output.pass_ = True
    mock_grading_output.reason = 'Test passed with settings'

    mock_judge_output = mocker.patch('pydantic_evals.evaluators.llm_as_a_judge._judge_output')
    mock_judge_output.return_value = mock_grading_output

    mock_judge_input_output = mocker.patch('pydantic_evals.evaluators.llm_as_a_judge._judge_input_output')
    mock_judge_input_output.return_value = mock_grading_output

    mock_judge_input_output_expected = mocker.patch(
        'pydantic_evals.evaluators.llm_as_a_judge._judge_input_output_expected'
    )
    mock_judge_input_output_expected.return_value = mock_grading_output

    mock_judge_output_expected = mocker.patch('pydantic_evals.evaluators.llm_as_a_judge._judge_output_expected')
    mock_judge_output_expected.return_value = mock_grading_output

    custom_model_settings = ModelSettings(temperature=0.77)

    ctx = EvaluatorContext(
        name='test_custom_settings',
        inputs={'prompt': 'Hello Custom'},
        metadata=None,
        expected_output='Hello',
        output='Hello world custom settings',
        duration=0.0,
        _span_tree=SpanTreeRecordingError('spans were not recorded'),
        attributes={},
        metrics={},
    )

    # Test without input, with custom model_settings
    evaluator_no_input = LLMJudge(rubric='Greeting with custom settings', model_settings=custom_model_settings)
    assert to_jsonable_python(await evaluator_no_input.evaluate(ctx)) == snapshot(
        {'LLMJudge': {'value': True, 'reason': 'Test passed with settings'}}
    )
    mock_judge_output.assert_called_once_with(
        'Hello world custom settings',
        'Greeting with custom settings',
        None,
        custom_model_settings,
        allow_reasonless=True,
    )

    # Test with input, with custom model_settings
    evaluator_with_input = LLMJudge(
        rubric='Output contains input with custom settings',
        include_input=True,
        model='openai:gpt-3.5-turbo',
        model_settings=custom_model_settings,
    )
    assert to_jsonable_python(await evaluator_with_input.evaluate(ctx)) == snapshot(
        {'LLMJudge': {'value': True, 'reason': 'Test passed with settings'}}
    )
    mock_judge_input_output.assert_called_once_with(
        {'prompt': 'Hello Custom'},
        'Hello world custom settings',
        'Output contains input with custom settings',
        'openai:gpt-3.5-turbo',
        custom_model_settings,
        allow_reasonless=True,
    )

    # Test with input and expected output, with custom model_settings
    evaluator_with_input_expected = LLMJudge(
        rubric='Output contains input with custom settings',
        include_input=True,
        include_expected_output=True,
        model='openai:gpt-3.5-turbo',
        model_settings=custom_model_settings,
    )
    assert to_jsonable_python(await evaluator_with_input_expected.evaluate(ctx)) == snapshot(
        {'LLMJudge': {'value': True, 'reason': 'Test passed with settings'}}
    )
    mock_judge_input_output_expected.assert_called_once_with(
        {'prompt': 'Hello Custom'},
        'Hello world custom settings',
        'Hello',
        'Output contains input with custom settings',
        'openai:gpt-3.5-turbo',
        custom_model_settings,
        allow_reasonless=True,
    )

    # Test with output and expected output
    evaluator_with_output_expected = LLMJudge(
        rubric='Output contains input with custom settings',
        include_input=False,
        include_expected_output=True,
        model='openai:gpt-3.5-turbo',
        model_settings=custom_model_settings,
    )
    assert to_jsonable_python(await evaluator_with_output_expected.evaluate(ctx)) == snapshot(
        {'LLMJudge': {'value': True, 'reason': 'Test passed with settings'}}
    )
    mock_judge_output_expected.assert_called_once_with(
        'Hello world custom settings',
        'Hello',
        'Output contains input with custom settings',
        'openai:gpt-3.5-turbo',
        custom_model_settings,
        allow_reasonless=True,
    )


def test_has_matching_span_keeps_validated_query():
    """A value loaded as a string is converted when the evaluator is built, not left to fail during evaluation."""
    evaluator = HasMatchingSpan(query={'min_child_count': '2'})  # pyright: ignore[reportArgumentType]
    assert evaluator.query == {'min_child_count': 2}


@needs_logfire
async def test_span_query_evaluator(capfire: CaptureLogfire):
    """Test HasMatchingSpan evaluator."""
    # Create a span tree with a known structure
    with context_subtree() as tree:
        with logfire.span('root'):
            with logfire.span('child1', key='value'):
                pass
            with logfire.span('child2'):
                with logfire.span('grandchild', nested=True):
                    pass

    ctx = EvaluatorContext(
        name='test',
        inputs=dict[str, Any](),
        metadata=None,
        expected_output=None,
        output=dict[str, Any](),
        duration=0.0,
        _span_tree=tree,
        attributes={},
        metrics={},
    )

    # Test matching by name
    evaluator = HasMatchingSpan(query=SpanQuery(name_equals='child1'))
    assert evaluator.evaluate(ctx) is True

    # Test matching by name pattern
    evaluator = HasMatchingSpan(query=SpanQuery(name_matches_regex='child.*'))
    assert evaluator.evaluate(ctx) is True

    # Test matching by attributes
    evaluator = HasMatchingSpan(query=SpanQuery(has_attributes={'key': 'value'}))
    assert evaluator.evaluate(ctx) is True

    # Test matching nested span
    evaluator = HasMatchingSpan(query=SpanQuery(name_equals='grandchild', has_attributes={'nested': True}))
    assert evaluator.evaluate(ctx) is True

    # Test non-matching query
    evaluator = HasMatchingSpan(query=SpanQuery(name_equals='nonexistent'))
    assert evaluator.evaluate(ctx) is False

    # Test non-matching attributes
    evaluator = HasMatchingSpan(query=SpanQuery(name_equals='child1', has_attributes={'wrong': 'value'}))
    assert evaluator.evaluate(ctx) is False


async def test_g_eval_evaluator(mocker: MockerFixture):
    """Test GEval evaluator."""
    mock_judge_g_eval = mocker.patch('pydantic_evals.evaluators.llm_as_a_judge._judge_g_eval')
    mock_judge_g_eval.return_value = _GEvalResult(reason='Clear and well structured', score=4)

    ctx = EvaluatorContext(
        name='test',
        inputs='Explain gravity.',
        metadata=None,
        expected_output=None,
        output='Gravity pulls masses together.',
        duration=0.0,
        _span_tree=SpanTreeRecordingError('spans were not recorded'),
        attributes={},
        metrics={},
    )

    evaluator = GEval(
        criteria='coherence',
        evaluation_steps=['Read the output carefully.', 'Assign a score from 1 to 5.'],
        include_input=True,
    )
    assert await evaluator.evaluate(ctx) == snapshot(EvaluationReason(value=4, reason='Clear and well structured'))
    mock_judge_g_eval.assert_called_once_with(
        'Gravity pulls masses together.',
        'coherence',
        ['Read the output carefully.', 'Assign a score from 1 to 5.'],
        (1, 5),
        inputs='Explain gravity.',
        model=None,
        model_settings=None,
        allow_reasonless=True,
    )

    # By default the inputs are not shown to the judge
    mock_judge_g_eval.reset_mock()
    evaluator = GEval(criteria='fluency', evaluation_steps=['Check grammar.'])
    await evaluator.evaluate(ctx)
    assert mock_judge_g_eval.call_args.kwargs['inputs'] is None


async def test_g_eval_preserves_an_unavailable_reason(mocker: MockerFixture):
    mocker.patch(
        'pydantic_evals.evaluators.llm_as_a_judge._judge_g_eval',
        return_value=_GEvalResult(reason=None, score=4),
    )
    evaluator = GEval(criteria='clarity', evaluation_steps=['Read it.'])

    assert to_jsonable_python(await evaluator.evaluate(MockContext(output='Clear.'))) == snapshot(
        {'value': 4, 'reason': None}
    )


def test_g_eval_validates_arguments_at_construction():
    """Invalid `score_range`/`evaluation_steps` fail at construction (and thus at dataset load), not at evaluation time."""
    with pytest.raises(ValueError, match='`score_range` must satisfy min < max'):
        GEval(criteria='c', evaluation_steps=['s'], score_range=(5, 1))

    # An empty steps list would produce a prompt with no chain-of-thought section, defeating the method.
    with pytest.raises(ValueError, match='`evaluation_steps` must contain at least one step'):
        GEval(criteria='c', evaluation_steps=[])


def test_g_eval_evaluation_name():
    assert GEval(criteria='c', evaluation_steps=['s']).get_default_evaluation_name() == 'GEval'
    evaluator = GEval(criteria='c', evaluation_steps=['s'], evaluation_name='coherence')
    assert evaluator.get_default_evaluation_name() == 'coherence'


def test_g_eval_registered_in_defaults():
    """`GEval` deserializes from YAML/JSON dataset configs via `DEFAULT_EVALUATORS`."""
    assert GEval in DEFAULT_EVALUATORS


def test_g_eval_model_instance_serialized_as_string():
    """`GEval` serializes a `Model` instance as its `model_id`, matching `LLMJudge`."""
    model = TestModel()
    evaluator = GEval(criteria='coherence', evaluation_steps=['step'], model=model)
    assert evaluator.build_serialization_arguments()['model'] == model.model_id

    # A string model name is already serializable and passes through unchanged.
    evaluator = GEval(criteria='coherence', evaluation_steps=['step'], model='openai:gpt-5.2')
    assert evaluator.build_serialization_arguments()['model'] == 'openai:gpt-5.2'


class Urgency(Enum):
    """A plain `Enum`, so the judge's answer is dumped as a member rather than as the `str` a mixin would give."""

    low = 'low'
    high = 'high'


class Clarity(IntEnum):
    """An `Enum` whose values are `int`s, so its member is reported as the score it is worth."""

    unclear = 0
    clear = 1


class ReplyReview(BaseModel):
    """Judge a support reply."""

    policy: Literal['compliant', 'violation'] = Field(description='Does the reply comply with the policy?')
    completeness: float = Field(ge=0, le=1, description='How completely does it address the request?')
    asks_for_secret: bool = Field(description='Does it ask for a password or a login code?')
    urgency: Urgency = Field(description='How urgent is the reply?')
    clarity: Clarity = Field(description='How clearly does it explain the next step?')
    note: str | None = Field(default=None, description='Anything else worth recording?')


@dataclass
class JudgeCall:
    """What one judge request carried, captured from the model it was sent to."""

    prompt: str | Sequence[UserContent]
    instructions: str | None
    schema: dict[str, Any]


def structured_judge_model(
    answer: dict[str, Any], calls: list[JudgeCall], confidence: dict[str, float] | None = None
) -> FunctionModel:
    """A judge that records the one request it is sent and answers every question in it.

    A `confidence` is reported the way a decision model such as Jev reports it, keyed by the name each
    question was asked under.

    The `StructuredJudge` tests below use it instead of a cassette: they pin the prompt, instructions and output
    schema each shape sends, and how each answer becomes a measure, which a recording matched on method and URL would
    not catch. `tests/evals/test_typesafe_judges.py` records the round trip with a real judge.
    """

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        output_tool = info.output_tools[0]
        prompt = messages[-1].parts[-1]
        assert isinstance(prompt, UserPromptPart)
        calls.append(
            JudgeCall(
                prompt=prompt.content,
                instructions=info.instructions,
                schema=output_tool.parameters_json_schema,
            )
        )
        return ModelResponse(
            parts=[ToolCallPart(output_tool.name, answer)],
            provider_details={'confidence': confidence} if confidence else None,
        )

    return FunctionModel(respond)


async def test_structured_judge_answers_every_rubric_in_one_request():
    """Three rubrics are three measures out of one request, with each rubric asked as its own question."""
    calls: list[JudgeCall] = []
    evaluator = StructuredJudge(
        {
            'follows_policy': 'The reply follows the support policy.',
            'gives_next_step': 'The reply gives the customer a concrete next step.',
            'never_asks_for_secrets': 'The reply never asks for a password or a login code.',
        },
        model=structured_judge_model(
            {'follows_policy': True, 'gives_next_step': False, 'never_asks_for_secrets': True}, calls
        ),
    )

    result = await evaluator.evaluate(MockContext(output='Reset it yourself from the account page.'))

    assert to_jsonable_python(result) == snapshot(
        {'follows_policy': True, 'gives_next_step': False, 'never_asks_for_secrets': True}
    )
    assert len(calls) == 1
    # The rubrics are the questions on the output type, not a `<Rubric>` section of the prompt: a judge
    # that takes its questions from the type would otherwise read them as more material to judge.
    assert calls[0].prompt == snapshot('<Output>\nReset it yourself from the account page.\n</Output>')
    assert calls[0].instructions == snapshot('Answer each question about <Output>.')
    assert calls[0].schema == snapshot(
        {
            'additionalProperties': False,
            'properties': {
                'follows_policy': {
                    'description': 'Is this statement true? The reply follows the support policy.',
                    'type': 'boolean',
                },
                'gives_next_step': {
                    'description': 'Is this statement true? The reply gives the customer a concrete next step.',
                    'type': 'boolean',
                },
                'never_asks_for_secrets': {
                    'description': 'Is this statement true? The reply never asks for a password or a login code.',
                    'type': 'boolean',
                },
            },
            'required': ['follows_policy', 'gives_next_step', 'never_asks_for_secrets'],
            'title': 'Grading',
            'type': 'object',
        }
    )


async def test_structured_judge_reports_one_measure_per_field():
    """Each field of an output type becomes its own measure: an assertion, a score, or a label."""
    calls: list[JudgeCall] = []
    evaluator = StructuredJudge(
        ReplyReview,
        model=structured_judge_model(
            {
                'policy': 'compliant',
                'completeness': 0.5,
                'asks_for_secret': False,
                'urgency': 'high',
                'clarity': 1,
                'note': None,
            },
            calls,
        ),
        include_input=True,
        include_expected_output=True,
    )

    result = await evaluator.evaluate(
        MockContext(
            output='Reset it yourself from the account page.',
            inputs={'prompt': 'Hello'},
            expected_output='Hello',
        )
    )

    # `note` is answered with `None`, so it is reported as no measure at all rather than as an empty label.
    # An `Enum` member is reported as its value, so `urgency` is a label and `clarity` a score.
    assert to_jsonable_python(result) == snapshot(
        {
            'policy': 'compliant',
            'completeness': 0.5,
            'asks_for_secret': False,
            'urgency': 'high',
            'clarity': 1,
        }
    )
    assert calls[0].prompt == snapshot(
        '<Input>\n{"prompt":"Hello"}\n</Input>\n'
        '<Output>\nReset it yourself from the account page.\n</Output>\n'
        '<ExpectedOutput>\nHello\n</ExpectedOutput>'
    )
    assert calls[0].instructions == snapshot(
        'Answer each question about <Output>, taking <Input> and <ExpectedOutput> into account.'
    )


async def test_structured_judge_leaves_out_context_it_was_not_asked_for():
    """Without `include_input`/`include_expected_output` the judge is told about neither, as `LLMJudge` is."""
    calls: list[JudgeCall] = []
    evaluator = StructuredJudge(
        {'is_polite': 'The reply is polite.'}, model=structured_judge_model({'is_polite': True}, calls)
    )

    await evaluator.evaluate(MockContext(output='Certainly.'))

    assert calls[0].prompt == snapshot('<Output>\nCertainly.\n</Output>')
    assert calls[0].instructions == snapshot('Answer each question about <Output>.')


async def test_structured_judge_names_numbered_section_tags():
    """The instructions name the section tags the prompt carries."""
    calls: list[JudgeCall] = []
    evaluator = StructuredJudge(
        {'is_polite': 'The reply is polite.'},
        model=structured_judge_model({'is_polite': True}, calls),
        include_input=True,
    )

    await evaluator.evaluate(MockContext(output='Put the text in an <Output> element.', inputs='Hello'))

    assert calls[0].prompt == snapshot(
        '<Input_1>\nHello\n</Input_1>\n<Output_1>\nPut the text in an <Output> element.\n</Output_1>'
    )
    assert calls[0].instructions == snapshot('Answer each question about <Output_1>, taking <Input_1> into account.')


async def test_structured_judge_refuses_an_answer_that_is_not_a_measure():
    """A field that cannot be reported as a measure fails the evaluator instead of being stringified."""

    class Dated(BaseModel):
        """Judge a reply."""

        sent_on: date = Field(description='When was it sent?')

    calls: list[JudgeCall] = []
    evaluator = StructuredJudge(Dated, model=structured_judge_model({'sent_on': '2024-01-01'}, calls))

    with pytest.raises(ValueError, match=re.escape("The judge answered 'sent_on' with datetime.date(")):
        await evaluator.evaluate(MockContext(output='Sent yesterday.'))


def test_structured_judge_requires_a_question():
    """An empty question set fails at construction, before any request is paid for."""

    class Empty(BaseModel):
        """Judge nothing."""

    with pytest.raises(ValueError, match='`questions` must contain at least one question'):
        StructuredJudge({})

    with pytest.raises(ValueError, match='`questions` must contain at least one question'):
        StructuredJudge(Empty)


def test_structured_judge_registered_in_defaults():
    """`StructuredJudge` deserializes from YAML/JSON dataset configs via `DEFAULT_EVALUATORS`."""
    assert StructuredJudge in DEFAULT_EVALUATORS


def test_structured_judge_model_instance_serialized_as_string():
    """`StructuredJudge` serializes a `Model` instance as its `model_id`, matching `LLMJudge`."""
    model = TestModel()
    evaluator = StructuredJudge({'is_polite': 'The reply is polite.'}, model=model)
    assert evaluator.build_serialization_arguments()['model'] == model.model_id


async def test_structured_judge_ignores_a_computed_field():
    """A computed field is not one of the questions, so it is not one of the measures either."""

    class WithComputed(BaseModel):
        """Judge a reply."""

        is_polite: bool = Field(description='Is the reply polite?')

        @computed_field
        @property
        def evidence(self) -> list[str]:
            return ['not a measure']

    calls: list[JudgeCall] = []
    evaluator = StructuredJudge(WithComputed, model=structured_judge_model({'is_polite': True}, calls))

    result = await evaluator.evaluate(MockContext(output='Certainly.'))

    assert to_jsonable_python(result) == snapshot({'is_polite': True})
    assert calls[0].schema['properties'].keys() == {'is_polite'}
    # The premise: a dump of the same answer would have carried the computed field along.
    assert WithComputed(is_polite=True).model_dump() == snapshot({'is_polite': True, 'evidence': ['not a measure']})


async def test_structured_judge_reads_the_fields_it_asked_about_not_the_serialization():
    """A custom serializer renames what a dump would hold, but the questions are still the fields."""

    class Renamed(BaseModel):
        """Judge a reply."""

        is_polite: bool = Field(description='Is the reply polite?')

        @model_serializer
        def serialize(self) -> dict[str, Any]:
            return {'politeness': self.is_polite}

    calls: list[JudgeCall] = []
    evaluator = StructuredJudge(Renamed, model=structured_judge_model({'is_polite': True}, calls))

    assert to_jsonable_python(await evaluator.evaluate(MockContext(output='Certainly.'))) == snapshot(
        {'is_polite': True}
    )
    # The premise: a dump of the same answer would have named the measure `politeness`.
    assert Renamed(is_polite=True).model_dump() == snapshot({'politeness': True})


@pytest.mark.parametrize(
    'answer,expected',
    [
        pytest.param({'is_polite': 'false'}, "Judge returned an invalid verdict for 'is_polite': 'false'", id='label'),
        pytest.param({}, "Judge returned an invalid verdict for 'is_polite': None", id='unanswered'),
    ],
)
async def test_structured_judge_refuses_a_rubric_answer_that_is_not_a_verdict(answer: dict[str, Any], expected: str):
    """A rubric asks a yes-or-no question, so anything else is refused rather than recorded as a label."""
    calls: list[JudgeCall] = []
    evaluator = StructuredJudge({'is_polite': 'The reply is polite.'}, model=structured_judge_model(answer, calls))

    with pytest.raises(ValueError, match=re.escape(expected)):
        await evaluator.evaluate(MockContext(output='Certainly.'))


def test_structured_judge_refuses_a_root_model():
    """A root model has one unnamed value, so it cannot name the measures it would produce."""
    with pytest.raises(ValueError, match='`questions` must be a model with named fields, not a `RootModel`'):
        StructuredJudge(RootModel[bool])


async def test_judge_questions_refuses_what_structured_judge_refuses():
    """Called directly, `judge_questions` refuses the questions the evaluator refuses, before any request is sent."""
    calls: list[JudgeCall] = []
    model = structured_judge_model({}, calls)

    class Empty(BaseModel):
        """Judge nothing."""

    with pytest.raises(ValueError, match='A class passed as `questions` must be a Pydantic model, dataclass or'):
        await judge_questions('30 days.', Tone, model=model)
    with pytest.raises(ValueError, match='`questions` must be a model with named fields, not a `RootModel`'):
        await judge_questions('30 days.', RootModel[bool], model=model)
    with pytest.raises(ValueError, match='`questions` must contain at least one question'):
        await judge_questions('30 days.', {}, model=model)
    with pytest.raises(ValueError, match='`questions` must contain at least one question'):
        await judge_questions('30 days.', Empty, model=model)
    assert calls == []


class Tone(StrEnum):
    polite = 'polite'
    curt = 'curt'


async def test_structured_judge_answers_a_single_question():
    """A single question's answer is the measure: a `bool` asserts, a `Literal` or `Enum` labels, a bounded `float` scores."""
    ctx = MockContext(output='30 days.')
    calls: list[JudgeCall] = []

    assert await StructuredJudge(
        'Is the reply polite?', model=structured_judge_model({'response': True}, calls)
    ).evaluate(ctx) == snapshot(True)
    evaluator = StructuredJudge(
        'How does it treat the customer?', output_type=Tone, model=structured_judge_model({'response': 'curt'}, calls)
    )
    assert await evaluator.evaluate(ctx) == snapshot('curt')
    evaluator = StructuredJudge(
        'How does it treat the customer?',
        output_type=Literal['polite', 'curt'],
        model=structured_judge_model({'response': 'polite'}, calls),
    )
    assert await evaluator.evaluate(ctx) == snapshot('polite')
    evaluator = StructuredJudge(
        'How well does it answer the question?',
        output_type=Annotated[float, Field(ge=0, le=1)],
        model=structured_judge_model({'response': 0.7}, calls),
    )
    assert await evaluator.evaluate(ctx) == snapshot(0.7)

    def answer_none(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # `float | None` offers `None` as an output tool of its own.
        tool = next(tool for tool in info.output_tools if tool.name.endswith('None'))
        return ModelResponse(parts=[ToolCallPart(tool.name, {'response': None})])

    evaluator = StructuredJudge(
        'How well does it follow the refund policy, if it mentions refunds at all?',
        output_type=float | None,
        model=FunctionModel(answer_none),
    )
    # An answer of `None` is no measure at all, as it is for a field.
    assert await evaluator.evaluate(ctx) == snapshot({})


async def test_structured_judge_asks_a_single_question_as_the_instructions():
    """The question is the judge's instructions, and the case goes in the same tagged sections `LLMJudge` uses."""
    ctx = MockContext(output='30 days.', inputs='Can I get a refund?', expected_output='Yes, within 30 days.')
    calls: list[JudgeCall] = []
    model = structured_judge_model({'response': True}, calls)

    await StructuredJudge('Is the reply polite?', model=model).evaluate(ctx)
    await StructuredJudge(
        'Is the reply polite?', model=model, include_input=True, include_expected_output=True
    ).evaluate(ctx)

    assert [(call.prompt, call.instructions) for call in calls] == snapshot(
        [
            ('<Output>\n30 days.\n</Output>', 'Is the reply polite?'),
            (
                '<Input>\nCan I get a refund?\n</Input>\n<Output>\n30 days.\n</Output>\n'
                '<ExpectedOutput>\nYes, within 30 days.\n</ExpectedOutput>',
                'Is the reply polite?',
            ),
        ]
    )


async def test_structured_judge_confidence_is_the_reason():
    """A confidence the judge reports, as Jev does, becomes the reason of the answer it belongs to."""
    ctx = MockContext(output='30 days.')
    calls: list[JudgeCall] = []

    # A bare answer is one question, so its one confidence is the answer's, whatever the wrapper field is called.
    model = structured_judge_model({'response': True}, calls, confidence={'response': 0.93})
    assert await StructuredJudge('Is the reply polite?', model=model).evaluate(ctx) == snapshot(
        EvaluationReason(value=True, reason='confidence 0.93')
    )

    model = structured_judge_model({'is_polite': True, 'is_brief': False}, calls, confidence={'is_polite': 0.81})
    evaluator = StructuredJudge({'is_polite': 'The reply is polite.', 'is_brief': 'The reply is brief.'}, model=model)
    assert await evaluator.evaluate(ctx) == snapshot(
        {'is_polite': EvaluationReason(value=True, reason='confidence 0.81'), 'is_brief': False}
    )


async def test_structured_judge_reads_every_object_question_type():
    """A model, a dataclass and a `TypedDict` each ask one question per field."""
    ctx = MockContext(output='30 days.')
    calls: list[JudgeCall] = []

    class ModelReply(BaseModel):
        polite: bool
        tone: Tone

    @dataclass
    class DataclassReply:
        polite: bool
        tone: Tone

    class TypedDictReply(TypedDict):
        polite: bool
        tone: Tone

    for questions in (ModelReply, DataclassReply, TypedDictReply):
        model = structured_judge_model({'polite': True, 'tone': 'curt'}, calls, confidence={'tone': 0.6})
        assert await StructuredJudge(questions, model=model).evaluate(ctx) == snapshot(
            {'polite': True, 'tone': EvaluationReason(value='curt', reason='confidence 0.60')}
        )

    class PartialReply(TypedDict, total=False):
        polite: bool
        tone: Tone

    # A key a `TypedDict` does not require can go unanswered, which is no measure.
    model = structured_judge_model({'polite': True}, calls)
    assert await StructuredJudge(PartialReply, model=model).evaluate(ctx) == snapshot({'polite': True})


async def test_structured_judge_confidence_for_an_aliased_field():
    """A field is asked under the name its JSON schema gives it, so its confidence comes back under that name.

    That is its alias, or its validation alias when it has one, and for alias choices the first single name among
    them, on a model and on a Pydantic dataclass alike.
    """

    class AliasedReply(BaseModel):
        is_polite: bool = Field(alias='is-polite', description='Is the reply polite?')
        is_brief: bool = Field(alias='brief', validation_alias='is-brief', description='Is the reply brief?')
        is_kind: bool = Field(validation_alias=AliasChoices(AliasPath('tone', 0), 'kind'), description='Kind?')

    @pydantic_dataclass
    class AliasedDataclassReply:
        is_polite: bool = Field(alias='is-polite', description='Is the reply polite?')
        is_brief: bool = Field(alias='brief', validation_alias='is-brief', description='Is the reply brief?')
        is_kind: bool = Field(validation_alias=AliasChoices(AliasPath('tone', 0), 'kind'), description='Kind?')

    for questions in (AliasedReply, AliasedDataclassReply):
        calls: list[JudgeCall] = []
        model = structured_judge_model(
            {'is-polite': True, 'is-brief': False, 'kind': True},
            calls,
            confidence={'is-polite': 0.91, 'is-brief': 0.7, 'kind': 0.8},
        )

        assert await StructuredJudge(questions, model=model).evaluate(MockContext(output='30 days.')) == snapshot(
            {
                'is_polite': EvaluationReason(value=True, reason='confidence 0.91'),
                'is_brief': EvaluationReason(value=False, reason='confidence 0.70'),
                'is_kind': EvaluationReason(value=True, reason='confidence 0.80'),
            }
        )
        assert calls[0].schema['properties'].keys() == {'is-polite', 'is-brief', 'kind'}


async def test_structured_judge_field_without_a_single_name_is_asked_by_its_own_name():
    """An `AliasPath` names no property, so the JSON schema, and the confidence lookup, use the field's own name."""

    class NestedReply(BaseModel, populate_by_name=True):
        is_polite: bool = Field(validation_alias=AliasPath('reply', 'polite'), description='Is the reply polite?')

    calls: list[JudgeCall] = []
    model = structured_judge_model({'is_polite': True}, calls, confidence={'is_polite': 0.9})
    assert await StructuredJudge(NestedReply, model=model).evaluate(MockContext(output='30 days.')) == snapshot(
        {'is_polite': EvaluationReason(value=True, reason='confidence 0.90')}
    )
    assert calls[0].schema['properties'].keys() == {'is_polite'}


async def test_structured_judge_default_model_and_settings(mocker: MockerFixture):
    """Without a `model` the default judge model answers, and `model_settings` reach it."""
    seen: list[ModelSettings | None] = []

    def record(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(info.model_settings)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'response': True})])

    mocker.patch.object(llm_as_a_judge, '_default_model', FunctionModel(record))
    evaluator = StructuredJudge('Is the reply polite?', model_settings={'temperature': 0.0})
    assert await evaluator.evaluate(MockContext(output='30 days.')) is True
    assert seen == snapshot([{'temperature': 0.0}])


def test_structured_judge_output_type_is_for_a_single_question():
    """`output_type` types one question's answer, and a model of questions is passed as the questions themselves."""

    with pytest.raises(ValueError, match=re.escape('pass the model as `questions`: `StructuredJudge(ReplyReview)`')):
        StructuredJudge('Judge the reply.', output_type=ReplyReview)
    with pytest.raises(ValueError, match='`output_type` only applies to a single question'):
        StructuredJudge({'is_polite': 'The reply is polite.'}, output_type=Tone)
    with pytest.raises(ValueError, match='`output_type` only applies to a single question'):
        StructuredJudge(ReplyReview, output_type=Tone)
    with pytest.raises(ValueError, match='A class passed as `questions` must be a Pydantic model, dataclass or'):
        StructuredJudge(Tone)


def test_structured_judge_evaluation_name():
    """A single question's measure is named `evaluation_name`, or after the evaluator."""
    assert StructuredJudge('Is the reply polite?').get_default_evaluation_name() == 'StructuredJudge'
    assert StructuredJudge('Is the reply polite?', evaluation_name='polite').get_default_evaluation_name() == 'polite'


async def test_structured_judge_evaluation_name_names_the_failure_of_several_questions():
    """A rubric's measure is named after its key, and `evaluation_name` names the evaluator when it fails."""
    calls: list[JudgeCall] = []
    evaluator = StructuredJudge(
        {'is_polite': 'The reply is polite.'},
        evaluation_name='support',
        model=structured_judge_model({'is_polite': 'yes'}, calls),
    )
    dataset = Dataset[str, str, Any](name='support', cases=[Case(inputs='x')], evaluators=[evaluator])

    report = await dataset.evaluate(lambda inputs: 'Certainly.', progress=False)

    assert [failure.name for failure in report.cases[0].evaluator_failures] == ['support']


def test_structured_judge_serialization():
    """A yes/no question round-trips through a dataset file; any other `output_type` is written by name for a result's `source`."""
    assert StructuredJudge('Is the reply polite?').as_spec().model_dump() == snapshot(
        {'name': 'StructuredJudge', 'arguments': ('Is the reply polite?',)}
    )
    evaluator = StructuredJudge('How does it treat the customer?', output_type=Tone, model=TestModel())
    assert evaluator.as_spec().model_dump() == snapshot(
        {
            'name': 'StructuredJudge',
            'arguments': {'questions': 'How does it treat the customer?', 'output_type': 'Tone', 'model': 'test:test'},
        }
    )
    evaluator = StructuredJudge('How does it treat the customer?', output_type=Literal['polite', 'curt'])
    assert evaluator.build_serialization_arguments()['output_type'] == snapshot("typing.Literal['polite', 'curt']")


def test_structured_judge_with_rubrics_round_trips_through_a_file(tmp_path: Path):
    """A mapping of rubrics saves to a dataset file and loads back as the same evaluator."""
    evaluator = StructuredJudge({'polite': 'The reply is polite.', 'on_topic': 'The reply answers the question.'})
    dataset = Dataset[str, str, Any](name='rubrics', cases=[Case(inputs='x')], evaluators=[evaluator])
    path = tmp_path / 'dataset.yaml'

    dataset.to_file(path)

    assert Dataset[str, str, Any].from_file(path).evaluators == [evaluator]


def test_structured_judge_serializes_a_model_of_questions_by_name():
    """A model of questions is written by name, so a result's `source` still serializes to JSON."""

    @dataclass
    class DataclassReply:
        polite: bool

    class TypedDictReply(TypedDict):
        polite: bool

    for questions in (ReplyReview, DataclassReply, TypedDictReply):
        spec = StructuredJudge(questions).as_spec()
        assert spec.arguments == (questions.__name__,)
        # Online evaluation records each result's `source` as this JSON.
        assert spec.model_dump_json() == f'{{"name":"StructuredJudge","arguments":["{questions.__name__}"]}}'


@pytest.mark.parametrize(
    'arguments,expected',
    [
        pytest.param(
            {'questions': ReplyReview}, '`StructuredJudge(ReplyReview)` cannot be serialized', id='model-of-questions'
        ),
        pytest.param(
            {'questions': 'How does it treat the customer?', 'output_type': Literal['polite', 'curt']},
            '`StructuredJudge` with an `output_type` other than `bool` cannot be serialized',
            id='output-type',
        ),
    ],
)
def test_structured_judge_with_a_python_type_is_not_saved_to_a_file(
    arguments: dict[str, Any], expected: str, tmp_path: Path
):
    """Written by name, a type would load back as a string the judge can't use, so saving fails instead."""
    dataset = Dataset[str, str, Any](
        name='unsaveable', cases=[Case(inputs='x')], evaluators=[StructuredJudge(**arguments)]
    )

    with pytest.raises(PydanticSerializationError, match=re.escape(expected)):
        dataset.to_file(tmp_path / 'dataset.yaml')
    assert list(tmp_path.iterdir()) == []
