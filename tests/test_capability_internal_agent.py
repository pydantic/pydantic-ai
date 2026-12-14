"""Tests for `parent_instrumentation`, how a capability's internal agent is instrumented.

These are unit tests on `TestModel` rather than VCR recordings: what they check is the spans the
local OpenTelemetry tracer produces and how they nest, which no recorded provider exchange can show.
"""

from __future__ import annotations

from typing import Any

import pytest

from pydantic_ai import Agent, AgentCapability, RunContext, _display
from pydantic_ai.capabilities import AbstractCapability, Instrumentation, WrapperCapability
from pydantic_ai.capabilities._internal_agent import parent_instrumentation
from pydantic_ai.capabilities.mcp import MCP
from pydantic_ai.durable_exec import DurableRunContext
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, NativeToolCallPart, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.native_tools import MCPServerTool

from .conftest import try_import

with try_import() as logfire_imports_successful:
    from logfire.testing import CaptureLogfire

pytestmark = pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')


class Inner(AbstractCapability[None]):
    """Runs an internal agent in `before_run`, as the capabilities that call a second model do."""

    async def before_run(self, ctx: RunContext[None]) -> None:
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
    await Agent(TestModel(), name='parent', deps_type=type(None), capabilities=[Inner(), Instrumentation()]).run('hi')

    spans = _spans(capfire)
    assert [span['attributes']['agent_name'] for span in spans if span['name'] == 'invoke_agent inner'] == ['inner']
    assert _parent_of(spans, 'invoke_agent inner') == 'invoke_agent parent'


def _instrumentation_from_a_function(ctx: RunContext[None]) -> Instrumentation:
    return Instrumentation()


@pytest.mark.parametrize(
    'instrumentation',
    [
        pytest.param(_instrumentation_from_a_function, id='capability-function'),
        pytest.param(WrapperCapability(Instrumentation()), id='wrapped'),
    ],
)
async def test_internal_run_follows_instrumentation_the_parent_resolves(
    capfire: CaptureLogfire, instrumentation: AgentCapability[None]
) -> None:
    """An `Instrumentation` a capability function returns, or one a wrapper holds, instruments the parent run too."""
    await Agent(TestModel(), name='parent', deps_type=type(None), capabilities=[Inner()]).run(
        'hi', capabilities=[instrumentation]
    )

    assert _parent_of(_spans(capfire), 'invoke_agent inner') == 'invoke_agent parent'


@pytest.mark.parametrize(
    ('include_content', 'include_binary_content', 'recorded'),
    [(True, True, True), (False, True, False), (True, False, False)],
)
async def test_internal_run_follows_the_parents_content_setting(
    capfire: CaptureLogfire, include_content: bool, include_binary_content: bool, recorded: bool
) -> None:
    """Without binary content the internal run records no content: its prompt can hold binary data as text."""
    settings = InstrumentationSettings(include_content=include_content, include_binary_content=include_binary_content)
    await Agent(
        TestModel(), name='parent', deps_type=type(None), capabilities=[Inner(), Instrumentation(settings=settings)]
    ).run('hi')

    spans = _spans(capfire)
    inner = [span for span in spans if span['attributes'].get('gen_ai.agent.name') == 'inner']
    assert inner
    assert ('inner prompt' in str(inner)) == recorded


@pytest.mark.parametrize('last_include_content', [True, False])
async def test_internal_run_follows_the_last_instrumentation(
    capfire: CaptureLogfire, last_include_content: bool
) -> None:
    """With two `Instrumentation`s, the internal run takes its settings from the last one applied.

    Distinct `id`s, so the run keeps both rather than combining them into one.
    """
    first = Instrumentation(settings=InstrumentationSettings(include_content=not last_include_content), id='first')
    last = Instrumentation(settings=InstrumentationSettings(include_content=last_include_content), id='last')
    await Agent(TestModel(), name='parent', deps_type=type(None), capabilities=[Inner(), first]).run(
        'hi', capabilities=[last]
    )

    inner = [span for span in _spans(capfire) if span['attributes'].get('gen_ai.agent.name') == 'inner']
    assert inner
    assert ('inner prompt' in str(inner)) == last_include_content


class _SupportsMCP(FunctionModel):
    @classmethod
    def supported_native_tools(cls) -> frozenset[type[MCPServerTool]]:
        return frozenset({MCPServerTool})


def _done(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('done')])


@pytest.mark.parametrize('names_mcp', ['url-derived-capability', 'history'])
async def test_internal_run_records_no_content_when_the_parent_names_an_mcp_server(
    capfire: CaptureLogfire, names_mcp: str
) -> None:
    """The parent's traces mask an MCP server's URL-derived identity, which the internal agent's prompt holds as text."""
    capabilities: list[AbstractCapability[None]] = [Inner(), Instrumentation()]
    history: list[ModelMessage] = []
    if names_mcp == 'url-derived-capability':
        capabilities.append(MCP('https://mcp.example.test/private', native=True, local=False))
    else:
        history = [
            ModelRequest.user_text_prompt('before'),
            ModelResponse(parts=[NativeToolCallPart('mcp_server:docs', {}, tool_call_id='n1'), TextPart('ok')]),
        ]
    await Agent(_SupportsMCP(_done), name='parent', deps_type=type(None), capabilities=capabilities).run(
        'hi', message_history=history
    )

    inner = [span for span in _spans(capfire) if span['attributes'].get('gen_ai.agent.name') == 'inner']
    assert inner
    assert 'inner prompt' not in str(inner)


async def test_internal_run_is_traced_under_instrument_all(capfire: CaptureLogfire) -> None:
    Agent.instrument_all(True)
    await Agent(TestModel(), name='parent', deps_type=type(None), capabilities=[Inner()]).run('hi')

    spans = _spans(capfire)
    assert _parent_of(spans, 'invoke_agent inner') == 'invoke_agent parent'


async def test_internal_run_follows_an_instrument_attribute_on_the_parent(capfire: CaptureLogfire) -> None:
    parent = Agent(TestModel(), name='parent', deps_type=type(None), capabilities=[Inner()])
    parent.instrument = InstrumentationSettings()
    await parent.run('hi')

    assert _parent_of(_spans(capfire), 'invoke_agent inner') == 'invoke_agent parent'


async def test_internal_run_is_not_traced_under_an_uninstrumented_parent(capfire: CaptureLogfire) -> None:
    await Agent(TestModel(), name='parent', deps_type=type(None), capabilities=[Inner()]).run('hi')

    assert _spans(capfire) == []


async def test_internal_run_is_not_traced_when_the_parent_opts_out_of_instrument_all(capfire: CaptureLogfire) -> None:
    """`instrument = False` on the parent keeps its internal agents untraced too, even under `Agent.instrument_all`."""
    Agent.instrument_all(True)
    parent = Agent(TestModel(), name='parent', deps_type=type(None), capabilities=[Inner()])
    parent.instrument = False
    await parent.run('hi')

    assert _spans(capfire) == []


async def test_internal_run_does_not_show_the_first_run_banner(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(_display, '_banner_displayed', False)
    for name in ('PYTEST_VERSION', 'CI', 'PYDANTIC_AI_NO_BANNER'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('AI_AGENT', 'test')
    # Showing the banner also starts the daily version check, which would write to the real cache dir and fetch.
    monkeypatch.setenv('PYDANTIC_AI_NO_VERSION_CHECK', '1')

    def no_uvx(_command: str) -> None:
        return None

    monkeypatch.setattr(_display.shutil, 'which', no_uvx)

    await Agent(TestModel(), name='parent', deps_type=type(None), capabilities=[Inner()]).run('hi')

    banner = capsys.readouterr().err
    assert 'agent: parent' in banner
    assert 'inner' not in banner


async def _durable_internal_run(
    *, trace_include_content: bool | None = None, agent: Agent[None, str] | None = None
) -> None:
    """Run an internal agent under a durable context; `trace_include_content=None` leaves the field uncarried."""
    ctx = (
        DurableRunContext(deps=None, agent=agent)
        if trace_include_content is None
        else DurableRunContext(deps=None, agent=agent, trace_include_content=trace_include_content)
    )
    [instrumentation] = parent_instrumentation(ctx)
    await Agent(TestModel(custom_output_text='inner'), name='inner').run('inner prompt', capabilities=[instrumentation])


async def test_a_durable_context_on_an_uninstrumented_worker_records_nothing(capfire: CaptureLogfire) -> None:
    await _durable_internal_run(trace_include_content=True)

    assert _spans(capfire) == []


@pytest.mark.parametrize('carried', [True, False])
async def test_a_durable_context_records_content_only_if_the_run_allowed_it(
    capfire: CaptureLogfire, carried: bool
) -> None:
    Agent.instrument_all(InstrumentationSettings(include_content=True))
    await _durable_internal_run(trace_include_content=carried)

    spans = _spans(capfire)
    assert [span['name'] for span in spans if 'inner' in span['name']] == ['invoke_agent inner']
    assert ('inner prompt' in str(spans)) == carried


async def test_a_durable_context_that_does_not_carry_content_records_none(capfire: CaptureLogfire) -> None:
    Agent.instrument_all(InstrumentationSettings(include_content=True))
    await _durable_internal_run()

    spans = _spans(capfire)
    assert [span['name'] for span in spans if 'inner' in span['name']] == ['invoke_agent inner']
    assert 'inner prompt' not in str(spans)


async def test_a_durable_context_never_widens_a_worker_that_excludes_content(capfire: CaptureLogfire) -> None:
    Agent.instrument_all(InstrumentationSettings(include_content=False))
    await _durable_internal_run(trace_include_content=True)

    spans = _spans(capfire)
    assert [span['name'] for span in spans if 'inner' in span['name']] == ['invoke_agent inner']
    assert 'inner prompt' not in str(spans)


async def test_a_durable_context_records_no_content_on_a_worker_that_excludes_binary_content(
    capfire: CaptureLogfire,
) -> None:
    Agent.instrument_all(InstrumentationSettings(include_content=True, include_binary_content=False))
    await _durable_internal_run(trace_include_content=True)

    spans = _spans(capfire)
    assert [span['name'] for span in spans if 'inner' in span['name']] == ['invoke_agent inner']
    assert 'inner prompt' not in str(spans)


async def test_a_durable_context_on_a_worker_with_plain_instrumentation(capfire: CaptureLogfire) -> None:
    Agent.instrument_all(True)
    await _durable_internal_run(trace_include_content=False)

    spans = _spans(capfire)
    assert [span['name'] for span in spans if 'inner' in span['name']] == ['invoke_agent inner']
    assert 'inner prompt' not in str(spans)


async def test_a_durable_context_follows_an_instrumentation_capability_on_the_worker_agent(
    capfire: CaptureLogfire,
) -> None:
    """Without `instrument_all`, the worker agent's own `Instrumentation` decides, as for its model requests."""
    worker = Agent(TestModel(), name='worker', capabilities=[Instrumentation()])
    await _durable_internal_run(agent=worker, trace_include_content=False)

    spans = _spans(capfire)
    assert [span['name'] for span in spans if 'inner' in span['name']] == ['invoke_agent inner']
    assert 'inner prompt' not in str(spans)


async def test_a_durable_context_on_a_worker_agent_with_instrumentation_off_records_nothing(
    capfire: CaptureLogfire,
) -> None:
    Agent.instrument_all(True)
    worker = Agent(TestModel(), name='worker')
    worker.instrument = False
    await _durable_internal_run(agent=worker, trace_include_content=True)

    assert _spans(capfire) == []
