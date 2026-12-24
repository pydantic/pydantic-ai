"""Tests for pydantic_evals._otel_emit — OTel event emission for online evals."""

from __future__ import annotations as _annotations

import importlib.util
import sys
from importlib.metadata import requires
from types import ModuleType
from typing import TYPE_CHECKING, Any

import pytest
from inline_snapshot import snapshot
from packaging.requirements import Requirement

from ..conftest import try_import

with try_import() as imports_successful:
    from opentelemetry import baggage as _baggage, context as _otel_context

    from pydantic_evals import _otel_emit as _otel_emit_module
    from pydantic_evals._otel_emit import build_parent_context, emit_otel_events
    from pydantic_evals.evaluators.evaluator import EvaluationResult, EvaluatorFailure, EvaluatorSpec
    from pydantic_evals.online import SpanReference

with try_import() as logfire_import_successful:
    from logfire.testing import CaptureLogfire

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='pydantic-evals not installed'),
    pytest.mark.skipif(not logfire_import_successful(), reason='logfire not installed'),
]


if TYPE_CHECKING or imports_successful():

    def _spec(name: str = 'Correctness') -> EvaluatorSpec:
        return EvaluatorSpec(name=name, arguments=None)

    def _result(
        name: str,
        value: Any,
        reason: str | None = None,
        evaluator_version: str | None = None,
    ) -> EvaluationResult:
        return EvaluationResult(
            name=name,
            value=value,
            reason=reason,
            source=_spec(name),
            evaluator_version=evaluator_version,
        )

    def _target(name: str = 'my_agent') -> str:
        return name


_RUN_ID = '00000000-0000-4000-8000-000000000000'


def test_emits_event_with_parent_span(capfire: CaptureLogfire):
    span_ref = SpanReference(trace_id='0' * 31 + '1', span_id='0' * 15 + '2')

    parent_ctx = build_parent_context(span_ref)
    assert parent_ctx is not None
    token = _otel_context.attach(parent_ctx)
    try:
        emit_otel_events(
            results=[_result('Correctness', True, reason='looks right')],
            failures=[],
            target=_target(),
            scoring_run_id=_RUN_ID,
        )
    finally:
        _otel_context.detach(token)

    finished = capfire.log_exporter.get_finished_logs()
    assert len(finished) == 1
    record = finished[0].log_record
    attrs = dict(record.attributes or {})

    assert record.event_name == 'gen_ai.evaluation.result'
    assert record.body == 'evaluation: Correctness=True'
    assert attrs['gen_ai.evaluation.name'] == 'Correctness'
    assert attrs['gen_ai.evaluation.score.value'] == 1.0
    assert attrs['gen_ai.evaluation.score.label'] == 'pass'
    assert attrs['gen_ai.evaluation.explanation'] == 'looks right'
    assert attrs['gen_ai.evaluation.target'] == 'my_agent'
    assert 'gen_ai.evaluation.evaluator.source' in attrs

    # Parented to referenced span.
    assert record.trace_id == 1
    assert record.span_id == 2


def test_record_attributes_per_result_kind(capfire: CaptureLogfire):
    """Every event carries the shared run id, and a score type derived from the value type."""
    failure = EvaluatorFailure(name='Judge', error_message='boom', error_stacktrace='tb', source=_spec('Judge'))
    emit_otel_events(
        results=[_result('Passed', True), _result('Accuracy', 1), _result('Tone', 'pass')],
        failures=[failure],
        target=_target('f'),
        scoring_run_id=_RUN_ID,
    )

    records = [dict(r.log_record.attributes or {}) for r in capfire.log_exporter.get_finished_logs()]
    assert records == snapshot(
        [
            {
                'logfire.scorer.run_id': '00000000-0000-4000-8000-000000000000',
                'gen_ai.evaluation.target': 'f',
                'gen_ai.evaluation.name': 'Passed',
                'gen_ai.evaluation.evaluator.source': '{"name":"Passed","arguments":null}',
                'gen_ai.evaluation.score.value': 1.0,
                'gen_ai.evaluation.score.label': 'pass',
                'logfire.scorer.score_type': 'pass_fail',
            },
            {
                'logfire.scorer.run_id': '00000000-0000-4000-8000-000000000000',
                'gen_ai.evaluation.target': 'f',
                'gen_ai.evaluation.name': 'Accuracy',
                'gen_ai.evaluation.evaluator.source': '{"name":"Accuracy","arguments":null}',
                'gen_ai.evaluation.score.value': 1.0,
                'logfire.scorer.score_type': 'numeric',
            },
            {
                'logfire.scorer.run_id': '00000000-0000-4000-8000-000000000000',
                'gen_ai.evaluation.target': 'f',
                'gen_ai.evaluation.name': 'Tone',
                'gen_ai.evaluation.evaluator.source': '{"name":"Tone","arguments":null}',
                'gen_ai.evaluation.score.label': 'pass',
                'logfire.scorer.score_type': 'categorical',
            },
            {
                'logfire.scorer.run_id': '00000000-0000-4000-8000-000000000000',
                'gen_ai.evaluation.target': 'f',
                'gen_ai.evaluation.name': 'Judge',
                'gen_ai.evaluation.evaluator.source': '{"name":"Judge","arguments":null}',
                'error.type': 'pydantic_evals.EvaluatorFailure',
                'gen_ai.evaluation.explanation': 'boom',
            },
        ]
    )


def test_bool_false_emits_fail_label(capfire: CaptureLogfire):
    emit_otel_events(
        results=[_result('X', False)],
        failures=[],
        target=_target('f'),
        scoring_run_id=_RUN_ID,
    )

    attrs = dict(capfire.log_exporter.get_finished_logs()[0].log_record.attributes or {})
    assert attrs['gen_ai.evaluation.score.value'] == 0.0
    assert attrs['gen_ai.evaluation.score.label'] == 'fail'


def test_numeric_score_only(capfire: CaptureLogfire):
    emit_otel_events(
        results=[_result('X', 0.73)],
        failures=[],
        target=_target('f'),
        scoring_run_id=_RUN_ID,
    )

    attrs = dict(capfire.log_exporter.get_finished_logs()[0].log_record.attributes or {})
    assert attrs['gen_ai.evaluation.score.value'] == 0.73
    assert 'gen_ai.evaluation.score.label' not in attrs


def test_string_label_only(capfire: CaptureLogfire):
    emit_otel_events(
        results=[_result('X', 'excellent')],
        failures=[],
        target=_target('f'),
        scoring_run_id=_RUN_ID,
    )

    attrs = dict(capfire.log_exporter.get_finished_logs()[0].log_record.attributes or {})
    assert attrs['gen_ai.evaluation.score.label'] == 'excellent'
    assert 'gen_ai.evaluation.score.value' not in attrs


def test_failure_emits_error_type_and_no_score(capfire: CaptureLogfire):
    failure = EvaluatorFailure(
        name='X',
        error_message='boom',
        error_stacktrace='tb',
        source=_spec('X'),
    )
    emit_otel_events(
        results=[],
        failures=[failure],
        target=_target('f'),
        scoring_run_id=_RUN_ID,
    )

    record = capfire.log_exporter.get_finished_logs()[0].log_record
    attrs = dict(record.attributes or {})
    assert attrs['error.type'] == 'pydantic_evals.EvaluatorFailure'
    assert attrs['gen_ai.evaluation.explanation'] == 'boom'
    assert 'gen_ai.evaluation.score.value' not in attrs
    assert 'gen_ai.evaluation.score.label' not in attrs
    # Failure events are emitted at WARN severity so log viewers can filter/highlight.
    assert record.severity_number is not None
    assert record.severity_number.name == 'WARN'


def test_evaluator_version_attribute(capfire: CaptureLogfire):
    emit_otel_events(
        results=[_result('X', True, evaluator_version='v2')],
        failures=[],
        target=_target('f'),
        scoring_run_id=_RUN_ID,
    )

    attrs = dict(capfire.log_exporter.get_finished_logs()[0].log_record.attributes or {})
    assert attrs['gen_ai.evaluation.evaluator.version'] == 'v2'


def test_no_version_attribute_when_none(capfire: CaptureLogfire):
    emit_otel_events(
        results=[_result('X', True)],
        failures=[],
        target=_target('f'),
        scoring_run_id=_RUN_ID,
    )

    attrs = dict(capfire.log_exporter.get_finished_logs()[0].log_record.attributes or {})
    assert 'gen_ai.evaluation.evaluator.version' not in attrs


def test_failure_carries_evaluator_version(capfire: CaptureLogfire):
    failure = EvaluatorFailure(
        name='X',
        error_message='boom',
        error_stacktrace='tb',
        source=_spec('X'),
        evaluator_version='v3',
    )
    emit_otel_events(
        results=[],
        failures=[failure],
        target=_target('f'),
        scoring_run_id=_RUN_ID,
    )

    attrs = dict(capfire.log_exporter.get_finished_logs()[0].log_record.attributes or {})
    assert attrs['gen_ai.evaluation.evaluator.version'] == 'v3'


def test_empty_results_and_failures_emits_nothing(capfire: CaptureLogfire):
    emit_otel_events(
        results=[],
        failures=[],
        target=_target('f'),
        scoring_run_id=_RUN_ID,
    )

    assert list(capfire.log_exporter.get_finished_logs()) == []


def test_failure_error_type_surfaces_actual_exception_class(capfire: CaptureLogfire):
    """`EvaluatorFailure.error_type` is surfaced on the event's `error.type` attribute."""
    failure = EvaluatorFailure(
        name='X',
        error_message='boom',
        error_stacktrace='tb',
        source=_spec('X'),
        error_type='ValueError',
    )
    emit_otel_events(
        results=[],
        failures=[failure],
        target=_target('f'),
        scoring_run_id=_RUN_ID,
    )

    attrs = dict(capfire.log_exporter.get_finished_logs()[0].log_record.attributes or {})
    assert attrs['error.type'] == 'ValueError'


def test_failure_without_error_message_omits_explanation(capfire: CaptureLogfire):
    failure = EvaluatorFailure(
        name='X',
        error_message='',
        error_stacktrace='tb',
        source=_spec('X'),
    )
    emit_otel_events(
        results=[],
        failures=[failure],
        target=_target('f'),
        scoring_run_id=_RUN_ID,
    )

    attrs = dict(capfire.log_exporter.get_finished_logs()[0].log_record.attributes or {})
    assert attrs['error.type'] == 'pydantic_evals.EvaluatorFailure'
    assert 'gen_ai.evaluation.explanation' not in attrs


def test_non_scalar_value_yields_no_score_attrs(capfire: CaptureLogfire):
    """Defensive: a value that isn't bool/int/float/str leaves score attrs unset."""
    # A `None` value bypasses the EvaluationScalar contract and exercises the fall-through.
    emit_otel_events(
        results=[_result('X', value=None)],
        failures=[],
        target=_target('f'),
        scoring_run_id=_RUN_ID,
    )

    attrs = dict(capfire.log_exporter.get_finished_logs()[0].log_record.attributes or {})
    assert 'gen_ai.evaluation.score.value' not in attrs
    assert 'gen_ai.evaluation.score.label' not in attrs


def test_body_formatting_for_score_types(capfire: CaptureLogfire):
    """The log body is a short human-readable summary shown in the live trace view."""
    emit_otel_events(
        results=[
            _result('Passed', True),
            _result('Failed', False),
            _result('Score', 0.73),
            _result('Whole', 5),
            _result('Tone', 'neutral'),
        ],
        failures=[],
        target=_target('f'),
        scoring_run_id=_RUN_ID,
    )

    bodies = [r.log_record.body for r in capfire.log_exporter.get_finished_logs()]
    assert bodies == [
        'evaluation: Passed=True',
        'evaluation: Failed=False',
        'evaluation: Score=0.73',
        'evaluation: Whole=5',
        "evaluation: Tone='neutral'",
    ]


def test_failure_body(capfire: CaptureLogfire):
    """Failure body includes the error message when present, name alone otherwise."""
    emit_otel_events(
        results=[],
        failures=[
            EvaluatorFailure(
                name='Judge',
                error_message='ValueError: bad input',
                error_stacktrace='tb',
                source=_spec('Judge'),
            ),
            EvaluatorFailure(
                name='Silent',
                error_message='',
                error_stacktrace='tb',
                source=_spec('Silent'),
            ),
        ],
        target=_target('f'),
        scoring_run_id=_RUN_ID,
    )

    bodies = [r.log_record.body for r in capfire.log_exporter.get_finished_logs()]
    assert bodies == ['evaluation: Judge failed: ValueError: bad input', 'evaluation: Silent failed']


def test_baggage_attached_to_event_attributes(capfire: CaptureLogfire):
    """Baggage from the current OTel context is copied onto each emitted event."""
    ctx = _baggage.set_baggage('tenant', 'acme', _baggage.set_baggage('user_id', '42'))
    token = _otel_context.attach(ctx)
    try:
        emit_otel_events(
            results=[_result('X', True)],
            failures=[],
            target=_target('f'),
            scoring_run_id=_RUN_ID,
        )
    finally:
        _otel_context.detach(token)

    attrs = dict(capfire.log_exporter.get_finished_logs()[0].log_record.attributes or {})
    assert attrs['tenant'] == 'acme'
    assert attrs['user_id'] == '42'


def test_baggage_does_not_overwrite_standard_attrs(capfire: CaptureLogfire):
    """Baggage cannot change the `gen_ai.evaluation.*` attributes an event writes itself."""
    ctx = _baggage.set_baggage('gen_ai.evaluation.target', 'baggage_target')
    ctx = _baggage.set_baggage('gen_ai.evaluation.score.label', 'baggage_label', ctx)
    token = _otel_context.attach(ctx)
    try:
        emit_otel_events(
            results=[_result('X', True)],
            failures=[],
            target=_target('real_target'),
            scoring_run_id=_RUN_ID,
        )
    finally:
        _otel_context.detach(token)

    attrs = dict(capfire.log_exporter.get_finished_logs()[0].log_record.attributes or {})
    assert attrs['gen_ai.evaluation.target'] == 'real_target'
    assert attrs['gen_ai.evaluation.score.label'] == 'pass'


def test_baggage_cannot_set_logfire_scorer_attrs(capfire: CaptureLogfire):
    """Baggage keys in the reserved `logfire.scorer.*` namespace are dropped, even where the record omits that key."""
    ctx = _baggage.set_baggage('logfire.scorer.score_type', 'numeric')
    ctx = _baggage.set_baggage('logfire.scorer.id', 'spoofed', ctx)
    token = _otel_context.attach(ctx)
    try:
        emit_otel_events(
            results=[],
            failures=[EvaluatorFailure(name='X', error_message='boom', error_stacktrace='tb', source=_spec('X'))],
            target=_target('f'),
            scoring_run_id=_RUN_ID,
        )
    finally:
        _otel_context.detach(token)

    record = capfire.log_exporter.get_finished_logs()[0].log_record
    attrs = dict(record.attributes or {})
    assert 'logfire.scorer.score_type' not in attrs
    assert 'logfire.scorer.id' not in attrs
    assert attrs['logfire.scorer.run_id'] == _RUN_ID
    # Log processors that copy a record's context baggage onto it (logfire>=6 does by default) find none.
    assert _baggage.get_all(record.context) == {}


def test_baggage_cannot_set_gen_ai_evaluation_or_error_type_attrs(capfire: CaptureLogfire):
    """Baggage cannot set `gen_ai.evaluation.*` or `error.type` attributes on an event; other baggage keys still land."""
    ctx = _baggage.set_baggage('gen_ai.evaluation.score.value', '1.0')
    ctx = _baggage.set_baggage('error.type', 'ValueError', ctx)
    ctx = _baggage.set_baggage('tenant', 'acme', ctx)
    token = _otel_context.attach(ctx)
    try:
        emit_otel_events(
            results=[_result('X', 'pass')],
            failures=[],
            target=_target('f'),
            scoring_run_id=_RUN_ID,
            include_baggage=True,
        )
    finally:
        _otel_context.detach(token)

    attrs = dict(capfire.log_exporter.get_finished_logs()[0].log_record.attributes or {})
    assert 'gen_ai.evaluation.score.value' not in attrs
    assert 'error.type' not in attrs
    assert attrs['tenant'] == 'acme'


def test_include_baggage_false_skips_snapshot(capfire: CaptureLogfire):
    """`include_baggage=False` omits baggage entirely."""
    ctx = _baggage.set_baggage('tenant', 'acme')
    token = _otel_context.attach(ctx)
    try:
        emit_otel_events(
            results=[_result('X', True)],
            failures=[],
            target=_target('f'),
            scoring_run_id=_RUN_ID,
            include_baggage=False,
        )
    finally:
        _otel_context.detach(token)

    record = capfire.log_exporter.get_finished_logs()[0].log_record
    assert 'tenant' not in dict(record.attributes or {})
    assert _baggage.get_all(record.context) == {}


def test_declares_opentelemetry_api_floor_for_log_record_export():
    """Checks the declared requirement because every install CI resolves gets a newer `opentelemetry-api`."""
    requirements = [Requirement(requirement) for requirement in requires('pydantic-evals') or []]
    [floor] = [r.specifier for r in requirements if r.name == 'opentelemetry-api']
    assert not floor.contains('1.36.0')
    assert floor.contains('1.37.0')


def test_fresh_copy_imports_opentelemetry_logs_when_available(monkeypatch: pytest.MonkeyPatch):
    """Simulates `opentelemetry-api` 1.46, the public `opentelemetry.logs` module the lock does not have yet.

    A fresh, unregistered copy of `_otel_emit` must import its log API from the stand-in module installed in
    `sys.modules`, so removing the guarded import disconnects the recording logger this test asserts on.
    """
    recordings: list[_otel_emit_module.LogRecord] = []

    class _RecordingLogger:
        def emit(self, record: _otel_emit_module.LogRecord) -> None:
            recordings.append(record)

    def _get_logger(name: str) -> _RecordingLogger:
        assert name == 'pydantic-evals'
        return _RecordingLogger()

    logs_module = ModuleType('opentelemetry.logs')
    logs_module.__dict__.update(
        {
            'LogRecord': _otel_emit_module.LogRecord,
            'SeverityNumber': _otel_emit_module.SeverityNumber,
            'get_logger': _get_logger,
        }
    )
    monkeypatch.setitem(sys.modules, 'opentelemetry.logs', logs_module)

    spec = importlib.util.find_spec('pydantic_evals._otel_emit')
    assert spec is not None and spec.loader is not None
    fresh_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh_module)

    fresh_module.emit_otel_events(
        results=[_result('Correctness', True, reason='looks right')],
        failures=[],
        target=_target(),
        scoring_run_id=_RUN_ID,
    )

    assert len(recordings) == 1
    assert recordings[0].event_name == 'gen_ai.evaluation.result'
    assert recordings[0].body == 'evaluation: Correctness=True'
