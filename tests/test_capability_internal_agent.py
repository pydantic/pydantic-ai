"""Tests for `parent_instrumentation`, how a capability's internal agent is instrumented."""

from __future__ import annotations

from typing import Any

import pytest

from pydantic_ai import Agent, BinaryContent, RunContext, _display
from pydantic_ai.capabilities import AbstractCapability, FileUnderstanding, Instrumentation
from pydantic_ai.capabilities._internal_agent import parent_instrumentation
from pydantic_ai.durable_exec import DurableRunContext
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile

from .conftest import try_import

with try_import() as logfire_imports_successful:
    from logfire.testing import CaptureLogfire

pytestmark = pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')


class Inner(AbstractCapability[Any]):
    """Runs an internal agent in `before_run`, as the capabilities that call a second model do."""

    async def before_run(self, ctx: RunContext[Any]) -> None:
        await Agent(TestModel(custom_output_text='inner'), name='inner').run(
            'inner prompt', capabilities=parent_instrumentation(ctx)
        )


def _spans(capfire: CaptureLogfire) -> list[dict[str, Any]]:
    return capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)


def _parent_of(spans: list[dict[str, Any]], name: str) -> str:
    by_id = {span['context']['span_id']: span['name'] for span in spans}
    span = next(span for span in spans if span['name'] == name)
    return by_id[span['parent']['span_id']]


async def test_internal_run_is_traced_under_an_instrumented_parent(capfire: CaptureLogfire) -> None:
    await Agent(TestModel(), name='parent', capabilities=[Inner(), Instrumentation()]).run('hi')

    spans = _spans(capfire)
    assert [span['attributes']['agent_name'] for span in spans if span['name'] == 'invoke_agent inner'] == ['inner']
    assert _parent_of(spans, 'invoke_agent inner') == 'invoke_agent parent'


@pytest.mark.parametrize('include_content', [True, False])
async def test_internal_run_follows_the_parents_content_setting(capfire: CaptureLogfire, include_content: bool) -> None:
    settings = InstrumentationSettings(include_content=include_content)
    await Agent(TestModel(), name='parent', capabilities=[Inner(), Instrumentation(settings=settings)]).run('hi')

    spans = _spans(capfire)
    inner = [span for span in spans if span['attributes'].get('gen_ai.agent.name') == 'inner']
    assert inner
    assert ('inner prompt' in str(inner)) == include_content


async def test_internal_run_is_traced_under_instrument_all(capfire: CaptureLogfire) -> None:
    Agent.instrument_all(True)
    try:
        await Agent(TestModel(), name='parent', capabilities=[Inner()]).run('hi')
    finally:
        Agent.instrument_all(False)

    spans = _spans(capfire)
    assert _parent_of(spans, 'invoke_agent inner') == 'invoke_agent parent'


async def test_internal_run_follows_an_instrument_attribute_on_the_parent(capfire: CaptureLogfire) -> None:
    parent = Agent(TestModel(), name='parent', capabilities=[Inner()])
    parent.instrument = InstrumentationSettings()
    await parent.run('hi')

    assert _parent_of(_spans(capfire), 'invoke_agent inner') == 'invoke_agent parent'


async def test_internal_run_is_not_traced_under_an_uninstrumented_parent(capfire: CaptureLogfire) -> None:
    await Agent(TestModel(), name='parent', capabilities=[Inner()]).run('hi')

    assert _spans(capfire) == []


async def test_internal_run_does_not_show_the_first_run_banner(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(_display, '_banner_displayed', False)
    for name in ('PYTEST_VERSION', 'CI', 'PYDANTIC_AI_NO_BANNER'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('AI_AGENT', 'test')
    monkeypatch.setattr(_display.shutil, 'which', lambda _command: None)

    await Agent(TestModel(), name='parent', capabilities=[Inner()]).run('hi')

    banner = capsys.readouterr().err
    assert 'agent: parent' in banner
    assert 'inner' not in banner


def test_a_durable_worker_context_leaves_the_internal_run_to_the_worker() -> None:
    assert parent_instrumentation(DurableRunContext(deps=None)) == []


async def test_file_understanding_describing_run_is_traced_under_the_agent_run(capfire: CaptureLogfire) -> None:
    text_only = TestModel(profile=ModelProfile(supports_image_input=False))
    describer = FunctionModel(lambda _messages, _info: ModelResponse(parts=[TextPart('a chart')]))
    agent = Agent(
        text_only, name='parent', capabilities=[FileUnderstanding(fallback_subagent_model=describer), Instrumentation()]
    )

    await agent.run(['Look:', BinaryContent(b'\x89PNG', media_type='image/png')])

    spans = _spans(capfire)
    describing = next(
        span for span in spans if span['name'].startswith('invoke_agent') and span['name'] != 'invoke_agent parent'
    )
    parent = next(span for span in spans if span['name'] == 'invoke_agent parent')
    assert describing['context']['trace_id'] == parent['context']['trace_id']
