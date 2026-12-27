"""The capabilities and toolsets a run used, as recorded on its agent run and model request spans.

`pydantic_ai.capabilities` and `pydantic_ai.toolsets` on the agent run span are keyed by the public
class path of the nearest Pydantic AI or Harness class, so a backend can index which classes a run
used by key alone; `pydantic_ai.active_capabilities` on each model request span lists the ids
active on that step.

These are unit tests rather than VCR tests: the claims are about attributes recorded on the spans of
in-memory model runs, which no provider exchange captures.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Any, Literal

import httpx
import httpx2
import pytest

from pydantic_ai import (
    Agent,
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RunContext,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai._instrumentation import public_class_path
from pydantic_ai._output import OutputToolset
from pydantic_ai.agent import AbstractAgent
from pydantic_ai.capabilities import (
    AbstractCapability,
    Capability,
    CombinedCapability,
    CompactionRequest,
    CompactionResult,
    DynamicCapability,
    Thinking,
)
from pydantic_ai.capabilities.instrumentation import Instrumentation
from pydantic_ai.capabilities.mcp import MCP
from pydantic_ai.exceptions import ModelContextWindowExceededError
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.toolsets import AbstractToolset, DynamicToolset, FunctionToolset

from ._inline_snapshot import snapshot
from .conftest import IsStr, try_import
from .function_model_prefix import TOOLS_CHANGE_MID_RUN

with try_import() as otel_sdk_installed:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

with try_import() as mcp_installed:
    from fastmcp import FastMCP

    from pydantic_ai._mcp_compat import is_mcp_sdk_v2
    from pydantic_ai.mcp import MCPToolset

MCP_SDK_V2 = mcp_installed() and is_mcp_sdk_v2()

pytestmark = [pytest.mark.skipif(not otel_sdk_installed(), reason='opentelemetry-sdk not installed')]


@dataclass
class BillingGuard(AbstractCapability[Any]):
    """A user-defined capability with no `id`, so the run assigns it one."""


def instrumentation(include_content: bool = True) -> tuple[Instrumentation, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    settings = InstrumentationSettings(include_content=include_content, tracer_provider=provider)
    return Instrumentation(settings=settings), exporter


def run_span_composition(exporter: InMemorySpanExporter) -> dict[str, Any]:
    (span,) = [span for span in exporter.get_finished_spans() if span.name.startswith('invoke_agent')]
    attributes = span.attributes or {}
    schema = json.loads(str(attributes['logfire.json_schema']))['properties']
    assert schema['pydantic_ai.capabilities'] == {'type': 'object'}
    assert schema['pydantic_ai.toolsets'] == {'type': 'object'}
    return {
        'capabilities': json.loads(str(attributes['pydantic_ai.capabilities'])),
        'toolsets': json.loads(str(attributes['pydantic_ai.toolsets'])),
    }


def active_capabilities_per_step(exporter: InMemorySpanExporter) -> list[list[str]]:
    steps: list[list[str]] = []
    for span in exporter.get_finished_spans():
        if span.name.startswith('chat ') and span.attributes:
            active = span.attributes['pydantic_ai.active_capabilities']
            assert isinstance(active, tuple)
            steps.append([str(capability_id) for capability_id in active])
    return steps


def tools() -> FunctionToolset[Any]:
    toolset = FunctionToolset[Any](id='crm')

    @toolset.tool_plain
    def lookup(customer: str) -> str:
        return f'{customer} is a customer.'

    return toolset


@pytest.mark.parametrize('mode', ['run', 'stream', 'iter'])
async def test_run_records_capabilities_and_toolsets(mode: Literal['run', 'stream', 'iter']) -> None:
    """Every way of running records the same composition when the run span closes."""
    capability, exporter = instrumentation()
    agent = Agent(TestModel(), capabilities=[capability, Thinking(), BillingGuard()], toolsets=[tools()])

    if mode == 'run':
        await agent.run('Hello')
    elif mode == 'stream':
        async with agent.run_stream('Hello') as result:
            await result.get_output()
    else:
        async with agent.iter('Hello') as run:
            async for _ in run:
                pass

    assert run_span_composition(exporter) == snapshot(
        {
            'capabilities': {
                'pydantic_ai.capabilities.Instrumentation': [
                    {'id': 'instrumentation', 'defer_loading': False, 'active': True}
                ],
                'pydantic_ai.capabilities.ToolSearch': [{'id': 'tool_search', 'defer_loading': False, 'active': True}],
                'pydantic_ai.capabilities.Thinking': [{'id': 'thinking', 'defer_loading': False, 'active': True}],
                'pydantic_ai.capabilities.AbstractCapability': [
                    {
                        'id': IsStr(regex=r'<billing_guard:[0-9a-f]{6}>'),
                        'user_class': 'tests.test_instrumentation_composition.BillingGuard',
                        'defer_loading': False,
                        'active': True,
                    }
                ],
            },
            'toolsets': {'pydantic_ai.toolsets.FunctionToolset': [{'id': 'crm'}]},
        }
    )
    assert active_capabilities_per_step(exporter) == snapshot(
        [
            ['instrumentation', 'tool_search', 'thinking', IsStr(regex=r'<billing_guard:[0-9a-f]{6}>')],
            ['instrumentation', 'tool_search', 'thinking', IsStr(regex=r'<billing_guard:[0-9a-f]{6}>')],
        ]
    )


async def test_deferred_capability_loaded_or_not() -> None:
    """A deferred capability the model loaded is active from the next step on; one it never loaded is not."""
    capability, exporter = instrumentation()
    billing = Capability[Any](id='billing', defer_loading=True, description='Billing.', instructions='Bill.')
    support = Capability[Any](id='support', defer_loading=True, description='Support.', instructions='Help.')
    responses = [ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'billing'})])]

    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return responses.pop(0) if responses else ModelResponse(parts=[TextPart('Done.')])

    agent = Agent(FunctionModel(model_function), capabilities=[capability, billing, support])

    await agent.run('Hello')

    assert run_span_composition(exporter)['capabilities'] == snapshot(
        {
            'pydantic_ai.capabilities.Instrumentation': [
                {'id': 'instrumentation', 'defer_loading': False, 'active': True}
            ],
            'pydantic_ai.capabilities.ToolSearch': [{'id': 'tool_search', 'defer_loading': False, 'active': True}],
            'pydantic_ai.capabilities.Capability': [
                {'id': 'billing', 'defer_loading': True, 'active': True},
                {'id': 'support', 'defer_loading': True, 'active': False},
            ],
        }
    )
    assert active_capabilities_per_step(exporter) == snapshot(
        [['instrumentation', 'tool_search'], ['instrumentation', 'tool_search', 'billing']]
    )


async def test_capabilities_a_factory_resolved_to_are_recorded_as_themselves() -> None:
    """A factory's capability is recorded under its own class, and a combined one as its members, not the wrapper."""
    capability, exporter = instrumentation()

    def combined(ctx: RunContext[Any]) -> AbstractCapability[Any]:
        return CombinedCapability([Capability(id='billing', instructions='Bill.'), BillingGuard()])

    def nothing(ctx: RunContext[Any]) -> AbstractCapability[Any] | None:
        return None

    agent = Agent(
        TestModel(),
        capabilities=[
            capability,
            lambda ctx: Thinking(),
            DynamicCapability(lambda ctx: Capability(id='support', instructions='Help.'), id='support_factory'),
            combined,
            nothing,
        ],
    )

    await agent.run('Hello')

    assert run_span_composition(exporter)['capabilities'] == snapshot(
        {
            'pydantic_ai.capabilities.Instrumentation': [
                {'id': 'instrumentation', 'defer_loading': False, 'active': True}
            ],
            'pydantic_ai.capabilities.ToolSearch': [{'id': 'tool_search', 'defer_loading': False, 'active': True}],
            'pydantic_ai.capabilities.Thinking': [{'id': 'thinking', 'defer_loading': False, 'active': True}],
            'pydantic_ai.capabilities.Capability': [
                {'id': 'support', 'defer_loading': False, 'active': True},
                {'id': 'billing', 'defer_loading': False, 'active': True},
            ],
            'pydantic_ai.capabilities.AbstractCapability': [
                {
                    'id': IsStr(regex=r'<billing_guard:[0-9a-f]{6}>'),
                    'user_class': 'tests.test_instrumentation_composition.BillingGuard',
                    'defer_loading': False,
                    'active': True,
                }
            ],
            'pydantic_ai.capabilities.DynamicCapability': [
                {'id': IsStr(regex=r'<dynamic_capability:[0-9a-f]{6}>'), 'defer_loading': False, 'active': True}
            ],
        }
    )
    assert active_capabilities_per_step(exporter) == snapshot(
        [
            [
                'instrumentation',
                'tool_search',
                'thinking',
                'support',
                'billing',
                IsStr(regex=r'<billing_guard:[0-9a-f]{6}>'),
                IsStr(regex=r'<dynamic_capability:[0-9a-f]{6}>'),
            ]
        ]
    )


@dataclass
class SupportBundle(CombinedCapability[Any]):
    """A user's bundle of capabilities, configured as one like Harness `Coder`."""


async def test_a_bundle_is_recorded_once_with_its_members() -> None:
    """A bundle is one record holding what it registers, a bundle inside it is one of its members, and a factory's is too."""
    capability, exporter = instrumentation()
    inner = SupportBundle([Capability(id='escalation', instructions='Escalate.')])

    def factory(ctx: RunContext[Any]) -> AbstractCapability[Any]:
        return SupportBundle([Capability(id='refunds', instructions='Refund.')])

    agent = Agent(
        TestModel(),
        capabilities=[
            capability,
            SupportBundle([Capability(id='billing', instructions='Bill.'), BillingGuard(), inner], id='support'),
            factory,
        ],
    )

    await agent.run('Hello')

    assert run_span_composition(exporter)['capabilities'] == snapshot(
        {
            'pydantic_ai.capabilities.Instrumentation': [
                {'id': 'instrumentation', 'defer_loading': False, 'active': True}
            ],
            'pydantic_ai.capabilities.ToolSearch': [{'id': 'tool_search', 'defer_loading': False, 'active': True}],
            'pydantic_ai.capabilities.CombinedCapability': [
                {
                    'id': 'support',
                    'user_class': 'tests.test_instrumentation_composition.SupportBundle',
                    'defer_loading': False,
                    'active': True,
                    'members': {
                        'pydantic_ai.capabilities.Capability': [
                            {'id': 'billing', 'defer_loading': False, 'active': True}
                        ],
                        'pydantic_ai.capabilities.AbstractCapability': [
                            {
                                'id': IsStr(regex=r'<billing_guard:[0-9a-f]{6}>'),
                                'user_class': 'tests.test_instrumentation_composition.BillingGuard',
                                'defer_loading': False,
                                'active': True,
                            }
                        ],
                        'pydantic_ai.capabilities.CombinedCapability': [
                            {
                                'user_class': 'tests.test_instrumentation_composition.SupportBundle',
                                'defer_loading': False,
                                'active': True,
                                'members': {
                                    'pydantic_ai.capabilities.Capability': [
                                        {'id': 'escalation', 'defer_loading': False, 'active': True}
                                    ]
                                },
                            }
                        ],
                    },
                },
                {
                    'user_class': 'tests.test_instrumentation_composition.SupportBundle',
                    'defer_loading': False,
                    'active': True,
                    'members': {
                        'pydantic_ai.capabilities.Capability': [
                            {'id': 'refunds', 'defer_loading': False, 'active': True}
                        ]
                    },
                },
            ],
        }
    )


@dataclass
class Rebinding(AbstractCapability[Any]):
    """A capability whose `for_agent` returns a fresh copy, as a bundle's bound members can be."""

    def for_agent(self, agent: AbstractAgent[Any, Any]) -> AbstractCapability[Any]:
        return replace(self)


async def test_an_overridden_bundle_is_recorded_with_its_rebound_members() -> None:
    """`override(capabilities=...)` records what its binding replaced, so a rebound member stays in its bundle."""
    capability, exporter = instrumentation()
    agent = Agent(TestModel(), capabilities=[capability])

    with agent.override(capabilities=[capability, SupportBundle([Rebinding(id='member')], id='support')]):
        await agent.run('Hello')

    assert run_span_composition(exporter)['capabilities']['pydantic_ai.capabilities.CombinedCapability'] == snapshot(
        [
            {
                'id': 'support',
                'user_class': 'tests.test_instrumentation_composition.SupportBundle',
                'defer_loading': False,
                'active': True,
                'members': {
                    'pydantic_ai.capabilities.AbstractCapability': [
                        {
                            'id': 'member',
                            'user_class': 'tests.test_instrumentation_composition.Rebinding',
                            'defer_loading': False,
                            'active': True,
                        }
                    ]
                },
            }
        ]
    )


async def test_a_deferred_bundle_is_recorded_with_its_own_id_and_state() -> None:
    """A deferred bundle registers itself, so its record uses its own id, `defer_loading` and `active`."""
    capability, exporter = instrumentation()
    deferred = SupportBundle(
        [Capability(id='refunds', instructions='Refund.')],
        id='refund_desk',
        description='Refund requests.',
        defer_loading=True,
    )
    agent = Agent(TestModel(call_tools=[]), capabilities=[capability, deferred])

    await agent.run('Hello')

    assert run_span_composition(exporter)['capabilities'] == snapshot(
        {
            'pydantic_ai.capabilities.Instrumentation': [
                {'id': 'instrumentation', 'defer_loading': False, 'active': True}
            ],
            'pydantic_ai.capabilities.CombinedCapability': [
                {
                    'id': 'refund_desk',
                    'user_class': 'tests.test_instrumentation_composition.SupportBundle',
                    'defer_loading': True,
                    'active': False,
                    'members': {
                        'pydantic_ai.capabilities.Capability': [
                            {'id': 'refunds', 'defer_loading': False, 'active': False}
                        ]
                    },
                }
            ],
            'pydantic_ai.capabilities.ToolSearch': [{'id': 'tool_search', 'defer_loading': False, 'active': True}],
        }
    )


@dataclass
class Desk(AbstractCapability[Any]):
    """A user capability whose `for_run` replaces it, as Harness `Skills` does: with a group, itself or another one."""

    becomes: Literal['group', 'group_with_itself', 'another']

    async def for_run(self, ctx: RunContext[Any]) -> AbstractCapability[Any]:
        if self.becomes == 'group':
            return CombinedCapability([Capability(id='refunds', instructions='Refund.'), BillingGuard()])
        if self.becomes == 'group_with_itself':
            # Nested, so the group holding it isn't the replacement itself.
            return CombinedCapability([CombinedCapability([self, Capability(id='invoices', instructions='Invoice.')])])
        return Thinking()


async def test_a_capability_its_for_run_replaced_is_recorded_with_what_it_became() -> None:
    """The configured capability is the record, holding what it became; one its replacement holds is registered."""
    capability, exporter = instrumentation()
    agent = Agent(
        TestModel(),
        capabilities=[
            capability,
            Desk('group', id='support'),
            Desk('group_with_itself', id='billing'),
            Desk('another'),
        ],
    )

    await agent.run('Hello')

    assert run_span_composition(exporter)['capabilities'] == snapshot(
        {
            'pydantic_ai.capabilities.Instrumentation': [
                {'id': 'instrumentation', 'defer_loading': False, 'active': True}
            ],
            'pydantic_ai.capabilities.ToolSearch': [{'id': 'tool_search', 'defer_loading': False, 'active': True}],
            'pydantic_ai.capabilities.AbstractCapability': [
                {
                    'id': 'support',
                    'user_class': 'tests.test_instrumentation_composition.Desk',
                    'defer_loading': False,
                    'active': True,
                    'members': {
                        'pydantic_ai.capabilities.Capability': [
                            {'id': 'refunds', 'defer_loading': False, 'active': True}
                        ],
                        'pydantic_ai.capabilities.AbstractCapability': [
                            {
                                'id': IsStr(regex=r'<billing_guard:[0-9a-f]{6}>'),
                                'user_class': 'tests.test_instrumentation_composition.BillingGuard',
                                'defer_loading': False,
                                'active': True,
                            }
                        ],
                    },
                },
                {
                    'id': 'billing',
                    'user_class': 'tests.test_instrumentation_composition.Desk',
                    'defer_loading': False,
                    'active': True,
                    'members': {
                        'pydantic_ai.capabilities.Capability': [
                            {'id': 'invoices', 'defer_loading': False, 'active': True}
                        ]
                    },
                },
                {
                    'user_class': 'tests.test_instrumentation_composition.Desk',
                    'defer_loading': False,
                    'active': True,
                    'members': {
                        'pydantic_ai.capabilities.Thinking': [
                            {'id': 'thinking', 'defer_loading': False, 'active': True}
                        ]
                    },
                },
            ],
        }
    )


@dataclass
class Keeper(AbstractCapability[Any]):
    """A user capability whose `for_run` group keeps it, as itself or as a copy, beside another capability."""

    copies_on: Literal['for_agent', 'for_run']

    async def for_run(self, ctx: RunContext[Any]) -> AbstractCapability[Any]:
        kept = replace(self) if self.copies_on == 'for_run' else self
        return CombinedCapability([kept, Capability(id='other', instructions='Other.')])

    def for_agent(self, agent: AbstractAgent[Any, Any]) -> AbstractCapability[Any]:
        return replace(self) if self.copies_on == 'for_agent' else self


@pytest.mark.parametrize('copies_on', ['for_agent', 'for_run'])
async def test_a_capability_its_replacement_keeps_as_a_copy_is_recorded_once(
    copies_on: Literal['for_agent', 'for_run'],
) -> None:
    """The copy `for_agent` or `for_run` made is the configured capability, not a second one inside it.

    In-process composition of the capability tree, so no model request matters and there's nothing to record.
    """
    capability, exporter = instrumentation()
    agent = Agent(TestModel(), capabilities=[capability, Keeper(copies_on, id='keeper')])

    await agent.run('Hello')

    assert run_span_composition(exporter)['capabilities'] == snapshot(
        {
            'pydantic_ai.capabilities.Instrumentation': [
                {'id': 'instrumentation', 'defer_loading': False, 'active': True}
            ],
            'pydantic_ai.capabilities.ToolSearch': [{'id': 'tool_search', 'defer_loading': False, 'active': True}],
            'pydantic_ai.capabilities.AbstractCapability': [
                {
                    'id': 'keeper',
                    'user_class': 'tests.test_instrumentation_composition.Keeper',
                    'defer_loading': False,
                    'active': True,
                    'members': {
                        'pydantic_ai.capabilities.Capability': [{'id': 'other', 'defer_loading': False, 'active': True}]
                    },
                }
            ],
        }
    )


@dataclass
class BundlingKeeper(AbstractCapability[Any]):
    """A user capability whose `for_run` keeps a copy of it inside a bundle of its own."""

    async def for_run(self, ctx: RunContext[Any]) -> AbstractCapability[Any]:
        return SupportBundle([replace(self), Capability(id='other', instructions='Other.')])


async def test_a_capability_its_replacement_keeps_inside_a_bundle_is_recorded_once() -> None:
    """The copy is the configured capability even inside the replacement's bundle, which it then holds.

    In-process composition of the capability tree, so no model request matters and there's nothing to record.
    """
    capability, exporter = instrumentation()
    agent = Agent(TestModel(), capabilities=[capability, BundlingKeeper(id='keeper')])

    await agent.run('Hello')

    assert run_span_composition(exporter)['capabilities']['pydantic_ai.capabilities.AbstractCapability'] == snapshot(
        [
            {
                'id': 'keeper',
                'user_class': 'tests.test_instrumentation_composition.BundlingKeeper',
                'defer_loading': False,
                'active': True,
                'members': {
                    'pydantic_ai.capabilities.CombinedCapability': [
                        {
                            'user_class': 'tests.test_instrumentation_composition.SupportBundle',
                            'defer_loading': False,
                            'active': True,
                            'members': {
                                'pydantic_ai.capabilities.Capability': [
                                    {'id': 'other', 'defer_loading': False, 'active': True}
                                ]
                            },
                        }
                    ]
                },
            }
        ]
    )


async def test_a_lowered_bundle_is_recorded_as_configured() -> None:
    """`with_authority` lowers a bundle's pieces, nested bundles included, and the record still holds them."""
    capability, exporter = instrumentation()
    inner = SupportBundle([Capability(id='escalation', instructions='Escalate.')])
    bundle = SupportBundle([Capability(id='billing', instructions='Bill.'), inner], id='support')
    agent = Agent(TestModel(), capabilities=[capability, bundle.with_authority('user')])

    await agent.run('Hello')

    assert run_span_composition(exporter)['capabilities'] == snapshot(
        {
            'pydantic_ai.capabilities.Instrumentation': [
                {'id': 'instrumentation', 'defer_loading': False, 'active': True}
            ],
            'pydantic_ai.capabilities.ToolSearch': [{'id': 'tool_search', 'defer_loading': False, 'active': True}],
            'pydantic_ai.capabilities.CombinedCapability': [
                {
                    'id': 'support',
                    'user_class': 'tests.test_instrumentation_composition.SupportBundle',
                    'defer_loading': False,
                    'active': True,
                    'members': {
                        'pydantic_ai.capabilities.Capability': [
                            {'id': 'billing', 'defer_loading': False, 'active': True}
                        ],
                        'pydantic_ai.capabilities.CombinedCapability': [
                            {
                                'user_class': 'tests.test_instrumentation_composition.SupportBundle',
                                'defer_loading': False,
                                'active': True,
                                'members': {
                                    'pydantic_ai.capabilities.Capability': [
                                        {'id': 'escalation', 'defer_loading': False, 'active': True}
                                    ]
                                },
                            }
                        ],
                    },
                }
            ],
        }
    )


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_dynamic_toolset_is_recorded_as_resolved_on_each_step() -> None:
    """A `DynamicToolset` resolves per step, so the run records every toolset it resolved to."""
    capability, exporter = instrumentation()
    first = FunctionToolset[Any](id='first')

    @first.tool_plain
    def greet() -> str:
        return 'Hello.'

    second = tools()

    def pick(ctx: RunContext[Any]) -> AbstractToolset[Any]:
        return first if ctx.run_step <= 1 else second

    agent = Agent(TestModel(), capabilities=[capability], toolsets=[DynamicToolset(pick, per_run_step=True)])

    await agent.run('Hello')

    assert run_span_composition(exporter)['toolsets'] == snapshot(
        {'pydantic_ai.toolsets.FunctionToolset': [{'id': 'first'}, {'id': 'crm'}]}
    )


@pytest.mark.parametrize('include_content', [True, False])
async def test_url_derived_mcp_id_is_never_recorded(include_content: bool) -> None:
    """An id derived from an MCP server URL is withheld; the class and an explicit id are still recorded."""
    capability, exporter = instrumentation(include_content=include_content)
    derived = MCP('https://mcp.example.test/private/SENTINEL-path', native=True, local=False)
    explicit = MCP('https://other.example.test/mcp', id='docs', native=True, local=False)
    agent = Agent(
        FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('Done.')])),
        capabilities=[capability, derived, explicit],
    )

    await agent.run('Hello')

    assert run_span_composition(exporter)['capabilities']['pydantic_ai.capabilities.MCP'] == snapshot(
        [{'defer_loading': False, 'active': True}, {'id': 'docs', 'defer_loading': False, 'active': True}]
    )
    assert all('mcp.example.test' not in ids for ids in active_capabilities_per_step(exporter))
    assert 'mcp.example.test' not in str([span.attributes for span in exporter.get_finished_spans()])


@pytest.mark.skipif(not mcp_installed(), reason='fastmcp not installed')
@pytest.mark.parametrize('include_content', [True, False])
async def test_url_derived_mcp_toolset_id_is_never_recorded(include_content: bool) -> None:
    """An `MCPToolset` built from a URL without an `id` takes its hostname, which isn't recorded even with content.

    A toolset `id` the user chose is recorded either way.
    """
    server = FastMCP('test')

    @server.tool
    def ping() -> str:
        return 'pong'  # pragma: no cover

    app = server.http_app(stateless_http=True, json_response=True)
    client: httpx.AsyncClient | httpx2.AsyncClient
    if MCP_SDK_V2:
        client = httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app))
    else:
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app))
    toolset = MCPToolset('http://testserver/mcp', http_client=client)
    assert toolset.id == 'testserver'
    capability, exporter = instrumentation(include_content=include_content)
    agent = Agent(
        FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('Done.')])),
        capabilities=[capability],
        toolsets=[toolset, tools()],
    )
    try:
        async with app.router.lifespan_context(app):
            await agent.run('Hello')
    finally:
        await client.aclose()

    assert run_span_composition(exporter)['toolsets'] == snapshot(
        {'pydantic_ai.mcp.MCPToolset': [{}], 'pydantic_ai.toolsets.FunctionToolset': [{'id': 'crm'}]}
    )
    assert 'testserver' not in str([span.attributes for span in exporter.get_finished_spans()])


def test_class_path_passes_over_a_framework_class_not_exported_under_its_name() -> None:
    """A public-looking class only in a private module records as the nearest exported class it extends.

    Unit, not VCR: the claim is about the class path the helper resolves, which no provider exchange contains.
    """
    assert public_class_path(OutputToolset) == 'pydantic_ai.toolsets.AbstractToolset'


def test_class_path_is_the_public_path_when_no_export_is_in_sys_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    """The class path is the exported one even when the first lookup sees a `sys.modules` without the exporting modules.

    Or with a fresh copy of them, whose classes are copies of the ones the run holds.

    As in a Temporal workflow sandbox, whose `sys.modules` starts without them and whose importer passes the
    loaded `pydantic_ai` packages through on import. The path used to fall back to the private defining module
    there, and the cache kept that answer for the process. Unit, not VCR: it needs a `sys.modules` without the
    exporting modules, which a recorded run can't set up.
    """
    import builtins
    import sys
    from types import ModuleType, SimpleNamespace

    from pydantic_ai import _instrumentation
    from pydantic_ai.capabilities import ToolSearch

    host_modules = dict(sys.modules)
    sandbox_modules: dict[str, Any] = {}
    host_import = builtins.__import__

    def passthrough_import(name: str, *args: Any, **kwargs: Any) -> Any:
        parts = name.split('.')
        for depth in range(1, len(parts) + 1):
            prefix = '.'.join(parts[:depth])
            sandbox_modules[prefix] = host_modules[prefix]
        return host_import(name, *args, **kwargs)

    public_class_path.cache_clear()
    with monkeypatch.context() as sandbox:
        sandbox.setattr(_instrumentation, 'sys', SimpleNamespace(modules=sandbox_modules))
        sandbox.setattr(builtins, '__import__', passthrough_import)
        assert public_class_path(ToolSearch) == 'pydantic_ai.capabilities.ToolSearch'
        assert public_class_path(BillingGuard) == 'pydantic_ai.capabilities.AbstractCapability'
        assert public_class_path(OutputToolset) == 'pydantic_ai.toolsets.AbstractToolset'
    assert 'pydantic_ai.capabilities' in sandbox_modules

    # A sandbox that imports the package afresh exports copies of its classes, not the ones the run holds.
    fresh = ModuleType('pydantic_ai.capabilities')
    for cls in (ToolSearch, AbstractCapability):
        setattr(
            fresh,
            cls.__name__,
            type(cls.__name__, (), {'__module__': cls.__module__, '__qualname__': cls.__qualname__}),
        )
    public_class_path.cache_clear()
    with monkeypatch.context() as sandbox:
        sandbox.setattr(_instrumentation, 'sys', SimpleNamespace(modules={**host_modules, fresh.__name__: fresh}))
        assert public_class_path(ToolSearch) == 'pydantic_ai.capabilities.ToolSearch'
        assert public_class_path(BillingGuard) == 'pydantic_ai.capabilities.AbstractCapability'

    # Out of the sandbox, the cache holds the same public paths, and a fresh lookup agrees.
    assert public_class_path(ToolSearch) == 'pydantic_ai.capabilities.ToolSearch'
    public_class_path.cache_clear()
    assert public_class_path(ToolSearch) == 'pydantic_ai.capabilities.ToolSearch'
    assert public_class_path(BillingGuard) == 'pydantic_ai.capabilities.AbstractCapability'


async def test_overflow_resend_span_reports_compacted_input():
    @dataclass
    class Summarize(AbstractCapability[Any]):
        async def compact_history(self, ctx: RunContext[Any], request: CompactionRequest) -> CompactionResult:
            part = CompactionPart(content='SUMMARY')
            return CompactionResult(
                messages=[ModelRequest(parts=[part]), *request.messages[-1:]],
                part=part,
                handler='summarize',
            )

    sent: list[list[ModelMessage]] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append(list(messages))
        if len(sent) == 1:
            raise ModelContextWindowExceededError('m', 'too long')
        return ModelResponse(parts=[TextPart('ok')])

    instrumentation_capability, exporter = instrumentation()
    agent = Agent(FunctionModel(model), capabilities=[instrumentation_capability, Summarize()])
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('OLD QUESTION')]),
        ModelResponse(parts=[TextPart('OLD ANSWER')]),
    ]
    await agent.run('hi', message_history=history)

    chat_spans = [span for span in exporter.get_finished_spans() if span.name.startswith('chat ')]
    assert chat_spans
    chat_span = chat_spans[-1]
    assert chat_span.attributes is not None
    input_messages = str(chat_span.attributes['gen_ai.input.messages'])
    assert 'SUMMARY' in input_messages
    assert 'OLD QUESTION' not in input_messages
    assert 'OLD ANSWER' not in input_messages
