from __future__ import annotations as _annotations

import asyncio
from collections.abc import Awaitable, Callable, Generator, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pytest
from pydantic import TypeAdapter

from .._inline_snapshot import snapshot
from ..conftest import try_import

with try_import() as imports_successful:
    from pydantic_evals import Case, Dataset
    from pydantic_evals.evaluators._run_evaluator import run_evaluator
    from pydantic_evals.evaluators.context import EvaluatorContext
    from pydantic_evals.evaluators.evaluator import (
        EvaluationReason,
        EvaluationResult,
        Evaluator,
        EvaluatorFailure,
        EvaluatorOutput,
    )
    from pydantic_evals.otel._errors import SpanTreeRecordingError

with try_import() as logfire_import_successful:
    import logfire
    from logfire.testing import CaptureLogfire
    from opentelemetry.trace import INVALID_SPAN_CONTEXT, NonRecordingSpan, StatusCode

pytestmark = [pytest.mark.skipif(not imports_successful(), reason='pydantic-evals not installed')]

needs_logfire = pytest.mark.skipif(not logfire_import_successful(), reason='logfire not installed')


def test_evaluation_reason():
    """Test EvaluationReason class."""
    # Test with value only
    reason = EvaluationReason(value=True)
    assert reason.value is True
    assert reason.reason is None

    # Test with value and reason
    reason = EvaluationReason(value=42, reason='Perfect score')
    assert reason.value == 42
    assert reason.reason == 'Perfect score'

    # Test with string value
    reason = EvaluationReason(value='pass', reason='Test passed')
    assert reason.value == 'pass'
    assert reason.reason == 'Test passed'


def test_evaluation_result():
    """Test EvaluationResult class."""

    @dataclass
    class DummyEvaluator(Evaluator[Any, Any, Any]):
        def evaluate(self, ctx: EvaluatorContext) -> bool:
            raise NotImplementedError

    evaluator = DummyEvaluator()

    # Test basic result
    result = EvaluationResult(name='test', value=True, reason='Success', source=evaluator.as_spec())
    assert result.name == 'test'
    assert result.value is True
    assert result.reason == 'Success'
    assert result.source == evaluator.as_spec()

    # Test downcast with matching type
    downcast = result.downcast(bool)
    assert downcast is not None
    assert downcast.value is True

    # Test downcast with non-matching type
    downcast = result.downcast(int)
    assert downcast is None

    # Test downcast with multiple types
    downcast = result.downcast(int, bool)
    assert downcast is not None
    assert downcast.value is True


def test_strict_abc_meta():
    """Test _StrictABCMeta metaclass."""
    from abc import abstractmethod

    from pydantic_evals.evaluators.report_evaluator import ReportEvaluator

    # Subclasses that don't implement inherited abstract methods are rejected at definition time
    with pytest.raises(TypeError, match=r"must implement all abstract methods.*'evaluate'"):

        @dataclass
        class InvalidEvaluator(Evaluator[Any, Any, Any]):
            pass

    with pytest.raises(TypeError, match=r"must implement all abstract methods.*'evaluate'"):

        @dataclass
        class InvalidReportEvaluator(ReportEvaluator[Any, Any, Any]):
            pass

    # Subclasses that add new abstract methods but don't implement inherited ones are also rejected
    with pytest.raises(TypeError, match=r"must implement all abstract methods.*'evaluate'"):

        @dataclass
        class PartialAbstract(Evaluator[Any, Any, Any]):
            @abstractmethod
            def other(self) -> None: ...

    # Classes that define their own abstract methods (new abstract layers) are allowed
    # — this is how Evaluator and ReportEvaluator themselves work
    assert hasattr(Evaluator, '__abstractmethods__')
    assert 'evaluate' in Evaluator.__abstractmethods__
    assert hasattr(ReportEvaluator, '__abstractmethods__')
    assert 'evaluate' in ReportEvaluator.__abstractmethods__


if TYPE_CHECKING or imports_successful():  # pragma: no branch

    @dataclass
    class SimpleEvaluator(Evaluator[Any, Any, Any]):
        value: Any = True
        reason: str | None = None

        def evaluate(self, ctx: EvaluatorContext) -> bool | EvaluationReason:
            if self.reason is not None:
                return EvaluationReason(value=self.value, reason=self.reason)
            return self.value

    @dataclass
    class AsyncEvaluator(Evaluator[Any, Any, Any]):
        value: Any = True
        delay: float = 0.1

        async def evaluate(self, ctx: EvaluatorContext) -> bool:
            await asyncio.sleep(self.delay)
            return self.value

    @dataclass
    class MultiEvaluator(Evaluator[Any, Any, Any]):
        def evaluate(self, ctx: EvaluatorContext) -> dict[str, bool]:
            return {'test1': True, 'test2': False}

    class Deferred:
        """An awaitable that isn't a coroutine, like an `asyncio.Future` or `asyncio.Task`."""

        def __init__(self, value: bool) -> None:
            self.value = value

        def __await__(self) -> Generator[Any, Any, bool]:
            return self._resolve().__await__()

        async def _resolve(self) -> bool:
            return self.value

    @dataclass
    class DeferredEvaluator(Evaluator[Any, Any, Any]):
        def evaluate(self, ctx: EvaluatorContext) -> Awaitable[bool]:
            return Deferred(True)


async def test_evaluator_sync():
    """Test synchronous evaluator execution."""
    ctx = EvaluatorContext(
        name='test',
        inputs=dict[str, Any](),
        metadata=None,
        expected_output=None,
        output=dict[str, Any](),
        duration=0.0,
        _span_tree=SpanTreeRecordingError('did not record spans'),
        attributes={},
        metrics={},
    )

    # Test simple boolean result
    evaluator = SimpleEvaluator()
    result = evaluator.evaluate_sync(ctx)
    assert result is True

    # Test with reason
    evaluator = SimpleEvaluator(value=False, reason='Failed')
    result = evaluator.evaluate_sync(ctx)
    assert isinstance(result, EvaluationReason)
    assert result.value is False
    assert result.reason == 'Failed'

    # Test with dictionary result
    evaluator = MultiEvaluator()
    result = evaluator.evaluate_sync(ctx)
    assert isinstance(result, dict)
    assert result['test1'] is True
    assert result['test2'] is False


async def test_evaluator_async():
    """Test asynchronous evaluator execution."""
    ctx = EvaluatorContext(
        name='test',
        inputs=dict[str, Any](),
        metadata=None,
        expected_output=None,
        output=dict[str, Any](),
        duration=0.0,
        _span_tree=SpanTreeRecordingError('did not record spans'),
        attributes={},
        metrics={},
    )

    # Test async evaluator
    evaluator = AsyncEvaluator()
    result = await evaluator.evaluate_async(ctx)
    assert result is True

    # Test sync evaluator with async execution
    evaluator = SimpleEvaluator()
    result = await evaluator.evaluate_async(ctx)
    assert result is True


def _make_context() -> EvaluatorContext:
    return EvaluatorContext(
        name='test',
        inputs=dict[str, Any](),
        metadata=None,
        expected_output=None,
        output=dict[str, Any](),
        duration=0.0,
        _span_tree=SpanTreeRecordingError('did not record spans'),
        attributes={},
        metrics={},
    )


def test_evaluator_sync_awaits_non_coroutine_awaitable():
    """`evaluate_sync` runs an awaitable that isn't a coroutine to completion instead of returning it."""
    assert DeferredEvaluator().evaluate_sync(_make_context()) is True


async def test_evaluator_async_awaits_non_coroutine_awaitable():
    """`evaluate_async` awaits an awaitable that isn't a coroutine instead of returning it."""
    assert await DeferredEvaluator().evaluate_async(_make_context()) is True


async def test_evaluation_name():
    """Test evaluator name method."""
    evaluator = SimpleEvaluator()
    assert evaluator.get_serialization_name() == 'SimpleEvaluator'
    assert evaluator.get_default_evaluation_name() == 'SimpleEvaluator'


def test_evaluation_name_method_override():
    """Overriding `get_default_evaluation_name` customizes the name in reports."""

    @dataclass
    class CustomName(Evaluator[Any, Any, Any]):
        def evaluate(self, ctx: EvaluatorContext) -> bool:
            raise NotImplementedError

        def get_default_evaluation_name(self) -> str:
            return 'overridden'

    assert CustomName().get_default_evaluation_name() == 'overridden'


def test_evaluator_version_default_is_none():
    """The base `get_evaluator_version` returns None when no version is declared."""

    @dataclass
    class Unversioned(Evaluator[Any, Any, Any]):
        def evaluate(self, ctx: EvaluatorContext) -> bool:
            raise NotImplementedError

    assert Unversioned().get_evaluator_version() is None


def test_evaluator_version_method_override():
    """Overriding `get_evaluator_version` exposes the version to dispatch."""

    @dataclass
    class VersionedViaMethod(Evaluator[Any, Any, Any]):
        def evaluate(self, ctx: EvaluatorContext) -> bool:
            raise NotImplementedError

        def get_evaluator_version(self) -> str | None:
            return 'v3'

    assert VersionedViaMethod().get_evaluator_version() == 'v3'


def test_builtin_evaluators_evaluation_name_field():
    """Built-in evaluators expose `evaluation_name` as a constructor-set dataclass field."""
    from pydantic_evals.evaluators.common import Equals

    assert Equals(value=42, evaluation_name='int_match').get_default_evaluation_name() == 'int_match'
    assert Equals(value=42).get_default_evaluation_name() == 'Equals'


async def test_evaluator_serialization():
    """Test evaluator serialization."""

    @dataclass
    class ExampleEvaluator(Evaluator[Any, Any, Any]):
        value: int = 42
        optional: str | None = None
        default_value: bool = False
        default_factory_value: list[int] = field(default_factory=list[int])

        def evaluate(self, ctx: EvaluatorContext) -> bool:
            raise NotImplementedError

    # Test with default values
    evaluator = ExampleEvaluator()
    adapter = TypeAdapter(Evaluator)
    assert adapter.dump_python(evaluator, context=None) == snapshot({'arguments': None, 'name': 'ExampleEvaluator'})
    assert adapter.dump_python(evaluator, context={'use_short_form': True}) == snapshot('ExampleEvaluator')

    # Test with a single non-default value (first field) — uses tuple form
    evaluator = ExampleEvaluator(value=100)
    assert adapter.dump_python(evaluator, context=None) == snapshot({'arguments': [100], 'name': 'ExampleEvaluator'})
    assert adapter.dump_python(evaluator, context={'use_short_form': True}) == snapshot({'ExampleEvaluator': 100})

    # Test with a single non-default value (non-first field) — uses dict form
    evaluator = ExampleEvaluator(optional='test')
    spec = evaluator.as_spec()
    assert spec.arguments == {'optional': 'test'}
    assert adapter.dump_python(evaluator, context=None) == snapshot(
        {'arguments': {'optional': 'test'}, 'name': 'ExampleEvaluator'}
    )
    assert adapter.dump_python(evaluator, context={'use_short_form': True}) == snapshot(
        {'ExampleEvaluator': {'optional': 'test'}}
    )

    # Test with multiple non-default values
    evaluator = ExampleEvaluator(value=100, optional='test', default_value=True)
    assert adapter.dump_python(evaluator, context=None) == snapshot(
        {'arguments': {'default_value': True, 'optional': 'test', 'value': 100}, 'name': 'ExampleEvaluator'}
    )
    assert adapter.dump_python(evaluator, context={'use_short_form': True}) == snapshot(
        {'ExampleEvaluator': {'default_value': True, 'optional': 'test', 'value': 100}}
    )

    # Test with no arguments
    @dataclass
    class NoArgsEvaluator(Evaluator[Any, Any, Any]):
        def evaluate(self, ctx: EvaluatorContext) -> bool:
            raise NotImplementedError

    evaluator = NoArgsEvaluator()
    assert adapter.dump_python(evaluator, context=None) == snapshot({'arguments': None, 'name': 'NoArgsEvaluator'})
    assert adapter.dump_python(evaluator, context={'use_short_form': True}) == snapshot('NoArgsEvaluator')


async def test_run_evaluator():
    """Test run_evaluator function."""
    ctx = EvaluatorContext(
        name='test',
        inputs=dict[str, Any](),
        metadata=None,
        expected_output=None,
        output=dict[str, Any](),
        duration=0.0,
        _span_tree=SpanTreeRecordingError('did not record spans'),
        attributes={},
        metrics={},
    )

    # Test with simple boolean result
    evaluator = SimpleEvaluator()
    results = await run_evaluator(evaluator, ctx)
    adapter = TypeAdapter[Sequence[EvaluationResult] | EvaluatorFailure](Sequence[EvaluationResult] | EvaluatorFailure)
    assert adapter.dump_python(results) == snapshot(
        [
            {
                'name': 'SimpleEvaluator',
                'reason': None,
                'source': {'arguments': None, 'name': 'SimpleEvaluator'},
                'value': True,
                'evaluator_version': None,
            }
        ]
    )

    # Test with reason
    evaluator = SimpleEvaluator(value=False, reason='Failed')
    results = await run_evaluator(evaluator, ctx)
    assert adapter.dump_python(results) == snapshot(
        [
            {
                'name': 'SimpleEvaluator',
                'reason': 'Failed',
                'source': {'arguments': {'reason': 'Failed', 'value': False}, 'name': 'SimpleEvaluator'},
                'value': False,
                'evaluator_version': None,
            }
        ]
    )

    # Test with dictionary result
    evaluator = MultiEvaluator()
    results = await run_evaluator(evaluator, ctx)
    assert adapter.dump_python(results) == snapshot(
        [
            {
                'name': 'test1',
                'reason': None,
                'source': {'arguments': None, 'name': 'MultiEvaluator'},
                'value': True,
                'evaluator_version': None,
            },
            {
                'name': 'test2',
                'reason': None,
                'source': {'arguments': None, 'name': 'MultiEvaluator'},
                'value': False,
                'evaluator_version': None,
            },
        ]
    )

    # Test with async evaluator
    evaluator = AsyncEvaluator()
    results = await run_evaluator(evaluator, ctx)
    assert adapter.dump_python(results) == snapshot(
        [
            {
                'name': 'AsyncEvaluator',
                'reason': None,
                'source': {'arguments': None, 'name': 'AsyncEvaluator'},
                'value': True,
                'evaluator_version': None,
            }
        ]
    )


@needs_logfire
async def test_run_evaluator_without_an_evaluator_span_leaves_the_current_span_alone(
    capfire: CaptureLogfire, monkeypatch: pytest.MonkeyPatch
):
    """Without `logfire`, `logfire-api` opens no evaluator span, so the span that is current belongs to someone else.

    An exception whose message is withheld is then recorded nowhere, rather than on that span.

    A unit test, not a VCR one: it exercises the branch that records spans when no evaluator span exists, and there is
    no provider request for a cassette to capture.
    """

    def no_span(*args: object, **kwargs: object) -> nullcontext[NonRecordingSpan]:
        return nullcontext(NonRecordingSpan(INVALID_SPAN_CONTEXT))

    monkeypatch.setattr('pydantic_evals.evaluators._run_evaluator.logfire_span', no_span)

    class Raising(Evaluator):
        def evaluate(self, ctx: EvaluatorContext) -> bool:
            raise ValueError('could not judge')

    ctx = EvaluatorContext(
        name='test',
        inputs=None,
        metadata=None,
        expected_output=None,
        output=None,
        duration=0.0,
        _span_tree=SpanTreeRecordingError('did not record spans'),
        attributes={},
        metrics={},
    )
    with logfire.span('request'):
        failure = await run_evaluator(Raising(), ctx, include_content=False)

    assert isinstance(failure, EvaluatorFailure)
    assert failure.error_type == 'ValueError'
    assert [
        (span.name, span.status.status_code, len(span.events))
        for span in capfire.exporter.exported_spans
        if (span.attributes or {}).get('logfire.span_type') != 'pending_span'
    ] == [('request', StatusCode.UNSET, 0)]


class BoolScalar:
    """Has the shape of a NumPy scalar, so the conversion is tested on installs without NumPy."""

    def __init__(self, value: object, ndim: int = 0):
        self.value = value
        self.ndim = ndim

    def item(self) -> object:
        return self.value


async def _run_returning(output: object) -> list[EvaluationResult] | EvaluatorFailure:
    """Run an evaluator that returns `output`, which may be outside the declared return type, as NumPy values are."""

    @dataclass
    class Returning(Evaluator):
        def evaluate(self, ctx: EvaluatorContext) -> EvaluatorOutput:
            return output  # pyright: ignore[reportReturnType]

    ctx = EvaluatorContext(
        name='test',
        inputs=None,
        metadata=None,
        expected_output=None,
        output=None,
        duration=0.0,
        _span_tree=SpanTreeRecordingError('did not record spans'),
        attributes={},
        metrics={},
    )
    return await run_evaluator(Returning(), ctx)


BOOL_LIKE_FACTORIES = [
    pytest.param(lambda: BoolScalar(False), id='stand-in'),
    pytest.param(lambda: pytest.importorskip('numpy').bool_(False), id='numpy-bool'),
    pytest.param(lambda: pytest.importorskip('numpy').array(False), id='numpy-0d-array'),
]


# A bool-like value is outside `EvaluationReason`'s declared type, and converting it is what is under test.
@pytest.mark.parametrize('make_false', BOOL_LIKE_FACTORIES)
async def test_bool_like_scalar_is_recorded_as_a_bool(make_false: Callable[[], object]):
    """Not a VCR test: evaluator output validation makes no provider request for a cassette to record."""
    value = make_false()
    outputs: list[object] = [
        value,
        EvaluationReason(value=value, reason='why'),  # pyright: ignore[reportArgumentType]
        {'check': value},
        {'check': EvaluationReason(value=value, reason='why')},  # pyright: ignore[reportArgumentType]
    ]
    for output, reason in zip(outputs, [None, 'why', None, 'why']):
        results = await _run_returning(output)
        assert isinstance(results, list)
        assert [(result.value, result.reason) for result in results] == [(False, reason)]
        # `0.0 == False`, so the equality above does not tell a score from an assertion.
        assert results[0].value is False


# The value is outside the declared return type on purpose: recording it as an assertion is what is under test.
@pytest.mark.parametrize('make_false', BOOL_LIKE_FACTORIES)
async def test_bool_like_false_fails_the_report(make_false: Callable[[], object]):
    """Not a VCR test: evaluator output validation makes no provider request for a cassette to record."""
    value = make_false()

    @dataclass
    class Check(Evaluator):
        def evaluate(self, ctx: EvaluatorContext) -> EvaluatorOutput:
            return value  # pyright: ignore[reportReturnType]

    async def task(inputs: str) -> str:
        return inputs

    dataset = Dataset(name='bool-like', cases=[Case(name='case', inputs='x')], evaluators=[Check()])
    report = await dataset.evaluate(task, progress=False)
    case = report.cases[0]
    assert case.assertions['Check'].value is False
    assert case.scores == {}
    with pytest.raises(AssertionError):
        report.assert_passed()


async def test_numpy_integer_scalar_stays_a_score():
    """Not a VCR test: evaluator output validation makes no provider request for a cassette to record."""
    np = pytest.importorskip('numpy')
    results = await _run_returning(np.int64(3))
    assert isinstance(results, list)
    assert [(result.value, type(result.value)) for result in results] == [(3.0, float)]


@pytest.mark.parametrize(
    'make_value',
    [
        pytest.param(lambda: BoolScalar(True, ndim=1), id='stand-in-1d'),
        pytest.param(lambda: BoolScalar('yes'), id='stand-in-non-bool-item'),
        pytest.param(lambda: pytest.importorskip('numpy').array([True]), id='numpy-1d-array'),
    ],
)
async def test_other_array_likes_are_not_converted(make_value: Callable[[], object]):
    """Not a VCR test: evaluator output validation makes no provider request for a cassette to record."""
    failure = await _run_returning(make_value())
    assert isinstance(failure, EvaluatorFailure)
    assert failure.error_type == 'ValueError'
