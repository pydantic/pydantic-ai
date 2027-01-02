"""Tests for the `ManagedPrompt` capability (source package `pydantic_ai_harness.logfire`).

This directory is deliberately named `logfire_variables`, not `logfire`, even though it
tests the `pydantic_ai_harness.logfire` package. The pyright config scopes test-only report
overrides with `executionEnvironments = [{ root = 'tests' }]`, which makes `tests/` an import
root -- so a `tests/logfire/` directory would shadow the third-party `logfire` package for
every test file's `import logfire`. Keeping the directory off that name avoids the collision.

Style follows `tests/code_mode/test_code_mode.py`. All resolution runs
against the code default (no Logfire provider is configured), which is exactly the
safety-net behavior `ManagedPrompt` relies on. Each test uses a unique slug because the
default Logfire instance keeps its variable registry across `configure()` calls.
"""

from __future__ import annotations

import asyncio
import json
import warnings
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

import logfire
import pytest
from inline_snapshot import snapshot
from logfire.testing import CaptureLogfire
from logfire.variables import LabeledValue, Rollout, VariableConfig, VariablesConfig
from logfire.variables.abstract import NoOpVariableProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from pydantic import BaseModel
from pydantic_handlebars import HandlebarsParseError

from pydantic_ai import Agent, RunContext
from pydantic_ai.agent.spec import AgentSpec
from pydantic_ai.capabilities import Instrumentation
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import InstructionDeltaPart, ModelMessage, ModelRequest, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness import ManagedPrompt
from pydantic_ai_harness.logfire import ManagedPrompt as ManagedPromptFromPackage
from tests.harness._recording_durability import RecordingDurability
from tests.harness.conftest import IsPartialDict

DEFAULT = 'You are a helpful assistant.'


@pytest.fixture(autouse=True, scope='module')
def _configure_logfire() -> None:
    """Configure Logfire once so variable resolution does not warn (warnings are errors)."""
    logfire.configure(send_to_logfire=False, console=False)


def instructions_seen(result_messages: list[ModelMessage]) -> list[str]:
    """Collect the rendered instructions from each `ModelRequest` in a run."""
    return [m.instructions for m in result_messages if isinstance(m, ModelRequest) and m.instructions is not None]


# Span attributes whose values vary between runs (random ids, line numbers, the
# resolution span's merged-into-attributes JSON blob from Logfire) and would otherwise
# make snapshots non-deterministic. `attributes` here is the literal key Logfire emits
# on the resolve span containing the serialized targeting attributes -- it shadows the
# enclosing span attributes dict by name, so the pop targets the inner one.
# `logfire.metrics` only appears on logfire versions newer than the extra's floor,
# so keeping it would make the snapshots depend on the resolved logfire version.
# `model_request_parameters` is pydantic-ai's serialized internal request state; its
# schema grows with pydantic-ai releases (e.g. 2.14.0 added `ToolDefinition.toolset_id`),
# so keeping it would break the `test-latest` job on every such release. These tests
# assert baggage propagation, not the request payload.
_VOLATILE_SPAN_ATTRIBUTES = (
    'attributes',
    'code.lineno',
    'gen_ai.conversation.id',
    'gen_ai.agent.call.id',
    'logfire.metrics',
    'model_request_parameters',
)


@contextmanager
def _variables_provider_configured(capfire: CaptureLogfire, variables_config: VariablesConfig) -> Generator[None]:
    """Reconfigure Logfire with a local variables provider for the duration of the block.

    Restores the module's baseline configuration on exit so the change does not leak
    into other tests in this module (or any module collected after it).
    """
    logfire.configure(
        send_to_logfire=False,
        console=False,
        variables=logfire.LocalVariablesOptions(config=variables_config),
        additional_span_processors=[SimpleSpanProcessor(capfire.exporter)],
    )
    try:
        yield
    finally:
        logfire.configure(send_to_logfire=False, console=False)


def span_attributes(capfire: CaptureLogfire) -> list[dict[str, Any]]:
    """Each exported span as `{name, attributes}`, with volatile attributes dropped.

    Names identify which span the attributes belong to; everything else (ids, timing,
    parentage) is omitted to keep the snapshots focused and stable.
    """
    result: list[dict[str, Any]] = []
    for span in capfire.exporter.exported_spans_as_dict():
        attributes = span['attributes']
        for key in _VOLATILE_SPAN_ATTRIBUTES:
            attributes.pop(key, None)
        result.append({'name': span['name'], 'attributes': attributes})
    return result


def test_public_reexport() -> None:
    assert ManagedPrompt is ManagedPromptFromPackage


def test_no_variable_provider_is_configured() -> None:
    """The resolution tests in this module rely on the no-provider fallback; assert it.

    With a Logfire credential in `os.environ`, `logfire.configure()` lazily resolves a
    `LogfireRemoteVariableProvider` that writes to the real Logfire API from background
    threads, and the resolution tests then fail on span contents far from the cause.
    `conftest.py` removes ambient credentials; this test fails at the boundary if a
    credential still reaches the provider.
    """
    provider = logfire.DEFAULT_LOGFIRE_INSTANCE.config.get_variable_provider()
    assert isinstance(provider, NoOpVariableProvider)


def test_slug_becomes_prompt_variable_name() -> None:
    capability = ManagedPrompt('support_agent', default=DEFAULT)
    assert capability._variable.name == 'prompt__support_agent'  # pyright: ignore[reportPrivateUsage]


def test_hyphenated_slug_is_normalized() -> None:
    capability = ManagedPrompt('welcome-email', default=DEFAULT)
    assert capability._variable.name == 'prompt__welcome_email'  # pyright: ignore[reportPrivateUsage]


def test_slug_requires_default() -> None:
    with pytest.raises(TypeError, match='`default` is required'):
        ManagedPrompt('no_default_slug')


def test_explicit_logfire_instance_is_used() -> None:
    capability = ManagedPrompt('with_instance', default=DEFAULT, logfire_instance=logfire.DEFAULT_LOGFIRE_INSTANCE)
    assert capability._variable.name == 'prompt__with_instance'  # pyright: ignore[reportPrivateUsage]


def test_duplicate_slug_is_allowed() -> None:
    # Each ManagedPrompt builds its own backing variable, so the same slug can be declared
    # repeatedly (e.g. shared across agents) without the duplicate-registration error
    # `logfire.var` would raise.
    first = ManagedPrompt('shared_slug', default=DEFAULT)
    second = ManagedPrompt('shared_slug', default=DEFAULT)
    assert first._variable.name == second._variable.name == 'prompt__shared_slug'  # pyright: ignore[reportPrivateUsage]


def test_prompt_prefix_in_slug_warns_and_is_stripped() -> None:
    with pytest.warns(UserWarning, match='added automatically'):
        capability = ManagedPrompt('prompt__already_prefixed', default=DEFAULT)
    assert capability._variable.name == 'prompt__already_prefixed'  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize('name', ['has spaces', 'caf\u00e9', ''])
def test_invalid_slug_raises(name: str) -> None:
    # `logfire.var` only accepts ASCII names, so non-ASCII letters are rejected too.
    with pytest.raises(ValueError, match='not a valid managed prompt name'):
        ManagedPrompt(name, default=DEFAULT)


def test_template_variable_is_rejected() -> None:
    class Inputs(BaseModel):
        name: str

    template_var = logfire.template_var(
        name='prompt__template_var_slug', type=str, default='Hi {{name}}', inputs_type=Inputs
    )
    with pytest.raises(TypeError, match='does not support `TemplateVariable`'):
        ManagedPrompt(template_var)


def test_id_is_derived_from_the_prompt_name() -> None:
    assert ManagedPrompt('derived-id', default=DEFAULT).id == 'managed-prompt-derived_id'
    assert ManagedPrompt(logfire.var(name='prompt__derived_var', type=str, default=DEFAULT)).id == (
        'managed-prompt-derived_var'
    )
    assert ManagedPrompt(logfire.var(name='derived_custom', type=str, default=DEFAULT)).id == (
        'managed-prompt-derived_custom'
    )
    assert ManagedPrompt('derived_explicit', default=DEFAULT, id='support').id == 'support'


def test_agent_spec_schema_publishes_the_spec_expressible_fields() -> None:
    definitions = AgentSpec.model_json_schema_with_capabilities([ManagedPrompt])['$defs']

    assert set(definitions['spec_params_ManagedPrompt']['properties']) == {
        'name',
        'default',
        'label',
        'targeting_key',
        'attributes',
        'render_template',
        'id',
        'description',
        'defer_loading',
    }
    assert definitions['spec_params_ManagedPrompt']['required'] == ['name']


def test_loads_from_agent_spec() -> None:
    agent = Agent.from_spec(
        {
            'model': 'test',
            'capabilities': [
                {'ManagedPrompt': {'name': 'minimal', 'default': DEFAULT}},
                {
                    'ManagedPrompt': {
                        'name': 'long_form',
                        'default': DEFAULT,
                        'label': 'production',
                        'targeting_key': 'user-1',
                        'attributes': {'plan': 'pro'},
                        'render_template': True,
                        'description': 'Support prompt',
                        'logfire_instance': logfire.DEFAULT_LOGFIRE_INSTANCE,
                    }
                },
            ],
        },
        custom_capability_types=[ManagedPrompt],
    )

    minimal, long = [c for c in agent.root_capability.capabilities if isinstance(c, ManagedPrompt)]
    assert (minimal.id, minimal.label, minimal.render_template) == ('managed-prompt-minimal', None, False)
    assert (long.id, long.default, long.label, long.targeting_key, long.attributes, long.render_template) == (
        'managed-prompt-long_form',
        DEFAULT,
        'production',
        'user-1',
        {'plan': 'pro'},
        True,
    )
    assert long.description == 'Support prompt'
    assert long.logfire_instance is logfire.DEFAULT_LOGFIRE_INSTANCE


def test_two_with_the_same_name_raise_when_the_agent_is_built() -> None:
    with pytest.raises(UserError, match="Capability id 'managed-prompt-twice' is used by multiple capabilities"):
        Agent(
            TestModel(), capabilities=[ManagedPrompt('twice', default=DEFAULT), ManagedPrompt('twice', default=DEFAULT)]
        )


async def test_two_with_different_names_each_keep_their_block() -> None:
    seen: list[set[str]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append({str(part.id) for part in info.model_request_parameters.instruction_parts or ()})
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(respond),
        capabilities=[ManagedPrompt('first_block', default='First.'), ManagedPrompt('second_block', default='Second.')],
    )
    await agent.run('hello')

    assert seen == [{'capability:managed-prompt-first_block', 'capability:managed-prompt-second_block'}]


async def test_new_version_between_runs_is_appended() -> None:
    capability = ManagedPrompt('appended_slug', default=DEFAULT)
    agent = Agent(TestModel(), capabilities=[capability])
    first = await agent.run('hello')

    with capability._variable.override('Be terse.'):  # pyright: ignore[reportPrivateUsage]
        second = await agent.run('hello again', message_history=first.all_messages())

    # The conversation keeps the instructions it started with, and the new version follows as a change.
    assert instructions_seen(second.new_messages()) == [DEFAULT]
    changes = [
        part
        for message in second.new_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, InstructionDeltaPart)
    ]
    assert [(str(part.id), part.content) for part in changes] == [
        ('capability:managed-prompt-appended_slug', 'Be terse.')
    ]


async def test_new_rendered_version_between_runs_is_appended() -> None:
    @dataclass
    class Deps:
        name: str

    capability: ManagedPrompt[Deps] = ManagedPrompt(
        'appended_rendered', default='Hello {{name}}!', render_template=True
    )
    agent = Agent(TestModel(), deps_type=Deps, capabilities=[capability])
    first = await agent.run('hello', deps=Deps(name='Alice'))

    second = await agent.run('hello again', deps=Deps(name='Bob'), message_history=first.all_messages())

    # The conversation keeps the instructions it started with, and the newly rendered text follows as a change.
    assert instructions_seen(second.new_messages()) == ['Hello Alice!']
    changes = [
        part
        for message in second.new_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, InstructionDeltaPart)
    ]
    assert [(str(part.id), part.content) for part in changes] == [
        ('capability:managed-prompt-appended_rendered', 'Hello Bob!')
    ]


async def test_resolves_default_into_instructions() -> None:
    agent = Agent(TestModel(), capabilities=[ManagedPrompt('default_slug', default=DEFAULT)])

    result = await agent.run('hello')

    assert instructions_seen(result.all_messages()) == [DEFAULT]


async def test_accepts_prebuilt_variable() -> None:
    var = logfire.var(name='prompt__prebuilt', type=str, default=DEFAULT)
    agent = Agent(TestModel(), capabilities=[ManagedPrompt(var)])

    result = await agent.run('hello')

    assert instructions_seen(result.all_messages()) == [DEFAULT]


async def test_override_is_reflected() -> None:
    capability = ManagedPrompt('override_slug', default=DEFAULT)
    agent = Agent(TestModel(), capabilities=[capability])

    with capability._variable.override('Be terse.'):  # pyright: ignore[reportPrivateUsage]
        result = await agent.run('hello')

    assert instructions_seen(result.all_messages()) == ['Be terse.']


async def test_records_variable_resolution_span(capfire: CaptureLogfire) -> None:
    agent = Agent(TestModel(), capabilities=[ManagedPrompt('span_slug', default=DEFAULT)])

    await agent.run('hello')

    # Without `Instrumentation` the only span is the one Logfire records for resolving the
    # prompt variable -- the resolved value, label, version, and reason are captured as attributes.
    assert span_attributes(capfire) == snapshot(
        [
            {
                'name': 'Resolve variable prompt__span_slug',
                'attributes': {
                    'code.filepath': '_managed_prompt.py',
                    'code.function': '_resolve',
                    'targeting_key': 'null',
                    'logfire.msg_template': 'Resolve variable prompt__span_slug',
                    'logfire.msg': 'Resolve variable prompt__span_slug',
                    'logfire.span_type': 'span',
                    'name': 'prompt__span_slug',
                    'value': '"You are a helpful assistant."',
                    'label': 'null',
                    'version': 'null',
                    'reason': 'code_default',
                    'logfire.json_schema': '{"type":"object","properties":{"name":{},"targeting_key":{"type":"null"},"attributes":{"type":"object"},"value":{},"label":{"type":"null"},"version":{"type":"null"},"reason":{}}}',
                },
            }
        ]
    )


async def test_baggage_propagates_to_run_and_child_spans(capfire: CaptureLogfire) -> None:
    # `Instrumentation` produces the agent run / model request / tool spans; `ManagedPrompt`
    # runs outermost so its `logfire.variables.prompt__baggage_slug` baggage lands on all of them.
    # The resolution span itself precedes the open baggage context, so it carries no baggage attribute.
    agent = Agent(
        TestModel(),
        capabilities=[ManagedPrompt('baggage_slug', default=DEFAULT), Instrumentation()],
    )

    @agent.tool_plain
    def noop() -> str:
        return 'ok'

    await agent.run('hello')

    spans = span_attributes(capfire)

    # The resolution span opens before `ManagedPrompt` attaches its baggage, so it must not carry
    # the baggage attribute. Its remaining attributes are pinned by
    # `test_records_variable_resolution_span`; they are excluded from the snapshot below because
    # whether the span nests under the agent run span (picking up trace-derived attributes such as
    # the `targeting_key` rollout fallback) depends on the installed pydantic-ai version.
    resolution_span = spans.pop(0)
    assert resolution_span['name'] == 'Resolve variable prompt__baggage_slug'
    assert 'logfire.variables.prompt__baggage_slug' not in resolution_span['attributes']

    assert spans == snapshot(
        [
            {
                'name': 'chat test',
                'attributes': {
                    'gen_ai.operation.name': 'chat',
                    'gen_ai.provider.name': 'test',
                    'gen_ai.system': 'test',
                    'gen_ai.request.model': 'test',
                    'gen_ai.agent.name': 'agent',
                    'gen_ai.tool.definitions': '[{"type":"function","name":"noop","parameters":{"additionalProperties":false,"properties":{},"type":"object"}}]',
                    'logfire.span_type': 'span',
                    'logfire.msg': 'chat test',
                    'logfire.variables.prompt__baggage_slug': '<code_default>',
                    'pydantic_ai.active_capabilities': (
                        'managed-prompt-baggage_slug',
                        'instrumentation',
                        'tool_search',
                    ),
                    'gen_ai.input.messages': '[{"role":"user","parts":[{"type":"text","content":"hello"}]}]',
                    'gen_ai.output.messages': '[{"role":"assistant","parts":[{"type":"tool_call","id":"pyd_ai_tool_call_id__noop","name":"noop","arguments":{}}]}]',
                    'gen_ai.system_instructions': '[{"type":"text","content":"<pyai:context id=\\"capability:managed-prompt-baggage_slug\\">\\nYou are a helpful assistant.\\n</pyai:context>\\nA later <pyai:context> element with the same id replaces the earlier one and stays in effect until replaced again."}]',
                    'pydantic_ai.instructions': '[{"source":{"kind":"capability","id":"managed-prompt-baggage_slug"},"name":null,"dynamic":true}]',
                    'logfire.json_schema': '{"type":"object","properties":{"gen_ai.input.messages":{"type":"array"},"gen_ai.output.messages":{"type":"array"},"gen_ai.system_instructions":{"type":"array"},"pydantic_ai.instructions":{"type":"array"},"model_request_parameters":{"type":"object"}}}',
                    'gen_ai.usage.input_tokens': 51,
                    'gen_ai.usage.output_tokens': 2,
                    'gen_ai.response.model': 'test',
                },
            },
            {
                'name': 'execute_tool noop',
                'attributes': {
                    'gen_ai.operation.name': 'execute_tool',
                    'gen_ai.tool.name': 'noop',
                    'gen_ai.tool.call.id': 'pyd_ai_tool_call_id__noop',
                    'gen_ai.tool.call.arguments': '{}',
                    'gen_ai.agent.name': 'agent',
                    'logfire.msg': 'running tool: noop',
                    'logfire.json_schema': '{"type":"object","properties":{"gen_ai.tool.call.arguments":{"type":"object"},"gen_ai.tool.call.result":{"type":"object"},"gen_ai.tool.name":{},"gen_ai.tool.call.id":{}}}',
                    'logfire.span_type': 'span',
                    'logfire.variables.prompt__baggage_slug': '<code_default>',
                    'gen_ai.tool.call.result': 'ok',
                },
            },
            {
                'name': 'chat test',
                'attributes': {
                    'gen_ai.operation.name': 'chat',
                    'gen_ai.provider.name': 'test',
                    'gen_ai.system': 'test',
                    'gen_ai.request.model': 'test',
                    'gen_ai.agent.name': 'agent',
                    'gen_ai.tool.definitions': '[{"type":"function","name":"noop","parameters":{"additionalProperties":false,"properties":{},"type":"object"}}]',
                    'logfire.span_type': 'span',
                    'logfire.msg': 'chat test',
                    'logfire.variables.prompt__baggage_slug': '<code_default>',
                    'pydantic_ai.active_capabilities': (
                        'managed-prompt-baggage_slug',
                        'instrumentation',
                        'tool_search',
                    ),
                    'gen_ai.input.messages': '[{"role":"user","parts":[{"type":"text","content":"hello"}]},{"role":"assistant","parts":[{"type":"tool_call","id":"pyd_ai_tool_call_id__noop","name":"noop","arguments":{}}]},{"role":"user","parts":[{"type":"tool_call_response","id":"pyd_ai_tool_call_id__noop","name":"noop","result":"ok"}]}]',
                    'gen_ai.output.messages': '[{"role":"assistant","parts":[{"type":"text","content":"{\\"noop\\":\\"ok\\"}"}]}]',
                    'gen_ai.system_instructions': '[{"type":"text","content":"<pyai:context id=\\"capability:managed-prompt-baggage_slug\\">\\nYou are a helpful assistant.\\n</pyai:context>\\nA later <pyai:context> element with the same id replaces the earlier one and stays in effect until replaced again."}]',
                    'pydantic_ai.instructions': '[{"source":{"kind":"capability","id":"managed-prompt-baggage_slug"},"name":null,"dynamic":true}]',
                    'logfire.json_schema': '{"type":"object","properties":{"gen_ai.input.messages":{"type":"array"},"gen_ai.output.messages":{"type":"array"},"gen_ai.system_instructions":{"type":"array"},"pydantic_ai.instructions":{"type":"array"},"model_request_parameters":{"type":"object"}}}',
                    'gen_ai.usage.input_tokens': 52,
                    'gen_ai.usage.output_tokens': 6,
                    'gen_ai.response.model': 'test',
                },
            },
            {
                'name': 'invoke_agent agent',
                'attributes': {
                    'model_name': 'test',
                    'agent_name': 'agent',
                    'gen_ai.agent.name': 'agent',
                    'gen_ai.operation.name': 'invoke_agent',
                    'logfire.msg': 'agent run',
                    'logfire.span_type': 'span',
                    'logfire.variables.prompt__baggage_slug': '<code_default>',
                    'final_result': '{"noop":"ok"}',
                    'gen_ai.aggregated_usage.input_tokens': 103,
                    'gen_ai.aggregated_usage.output_tokens': 8,
                    'pydantic_ai.all_messages': '[{"role":"user","parts":[{"type":"text","content":"hello"}]},{"role":"assistant","parts":[{"type":"tool_call","id":"pyd_ai_tool_call_id__noop","name":"noop","arguments":{}}]},{"role":"user","parts":[{"type":"tool_call_response","id":"pyd_ai_tool_call_id__noop","name":"noop","result":"ok"}]},{"role":"assistant","parts":[{"type":"text","content":"{\\"noop\\":\\"ok\\"}"}]}]',
                    'gen_ai.system_instructions': '[{"type":"text","content":"<pyai:context id=\\"capability:managed-prompt-baggage_slug\\">\\nYou are a helpful assistant.\\n</pyai:context>\\nA later <pyai:context> element with the same id replaces the earlier one and stays in effect until replaced again."}]',
                    'pydantic_ai.instructions': '[{"source":{"kind":"capability","id":"managed-prompt-baggage_slug"},"name":null,"dynamic":true}]',
                    'pydantic_ai.capabilities': '{"pydantic_ai_harness.logfire.ManagedPrompt":[{"id":"managed-prompt-baggage_slug","defer_loading":false,"active":true}],"pydantic_ai.capabilities.Instrumentation":[{"id":"instrumentation","defer_loading":false,"active":true}],"pydantic_ai.capabilities.ToolSearch":[{"id":"tool_search","defer_loading":false,"active":true}]}',
                    'pydantic_ai.toolsets': '{}',
                    'logfire.json_schema': '{"type":"object","properties":{"pydantic_ai.all_messages":{"type":"array"},"gen_ai.system_instructions":{"type":"array"},"pydantic_ai.instructions":{"type":"array"},"pydantic_ai.capabilities":{"type":"object"},"pydantic_ai.toolsets":{"type":"object"},"final_result":{"type":"object"}}}',
                },
            },
        ]
    )


async def test_resolved_once_per_run_across_multiple_model_requests() -> None:
    capability = ManagedPrompt('once_slug', default=DEFAULT)
    agent = Agent(TestModel(), capabilities=[capability])

    @agent.tool_plain
    def noop() -> str:
        return 'ok'

    with patch.object(capability._variable, 'get', wraps=capability._variable.get) as spy:  # pyright: ignore[reportPrivateUsage]
        result = await agent.run('hello')

    # TestModel issues one request to call the tool and another for the final output,
    # so instructions render twice, but the variable is resolved exactly once.
    assert len(instructions_seen(result.all_messages())) == 2
    assert spy.call_count == 1


async def test_label_and_callable_targeting_and_attributes() -> None:
    capability = ManagedPrompt(
        'targeting_slug',
        default=DEFAULT,
        label='production',
        targeting_key=lambda ctx: f'run:{ctx.run_step}',
        attributes=lambda ctx: {'tier': 'enterprise'},
    )
    agent = Agent(TestModel(), capabilities=[capability])

    with patch.object(capability._variable, 'get', wraps=capability._variable.get) as spy:  # pyright: ignore[reportPrivateUsage]
        await agent.run('hello')

    spy.assert_called_once_with(
        targeting_key='run:0',
        attributes={'tier': 'enterprise'},
        label='production',
    )


async def test_static_targeting_and_attributes() -> None:
    capability = ManagedPrompt(
        'static_slug',
        default=DEFAULT,
        targeting_key='tenant-123',
        attributes={'tier': 'free'},
    )
    agent = Agent(TestModel(), capabilities=[capability])

    with patch.object(capability._variable, 'get', wraps=capability._variable.get) as spy:  # pyright: ignore[reportPrivateUsage]
        await agent.run('hello')

    spy.assert_called_once_with(
        targeting_key='tenant-123',
        attributes={'tier': 'free'},
        label=None,
    )


def test_instructions_none_outside_run() -> None:
    capability: ManagedPrompt[None] = ManagedPrompt('outside_slug', default=DEFAULT)
    instructions = capability.get_instructions()
    ctx = RunContext[None](
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        prompt=None,
        messages=[],
        run_step=0,
    )

    # Outside of `wrap_run` nothing has been resolved, so no instructions are contributed.
    assert capability.resolved is None
    assert instructions(ctx) is None


async def test_render_template_fills_from_deps() -> None:
    @dataclass
    class Deps:
        name: str

    capability: ManagedPrompt[Deps] = ManagedPrompt('render_slug', default='Hello {{name}}!', render_template=True)
    agent = Agent(TestModel(), deps_type=Deps, capabilities=[capability])

    result = await agent.run('hi', deps=Deps(name='Alice'))

    assert instructions_seen(result.all_messages()) == ['Hello Alice!']


async def test_resolved_property_exposes_active_resolution() -> None:
    capability = ManagedPrompt('exposed_slug', default=DEFAULT)
    agent = Agent(TestModel(), capabilities=[capability])
    captured: list[str | None] = []

    @agent.tool_plain
    def grab() -> str:
        # `resolved` exposes the full ResolvedVariable for the active run.
        resolved = capability.resolved
        captured.append(resolved.value if resolved is not None else None)
        return 'ok'

    await agent.run('hello')

    assert captured == [DEFAULT]
    # The resolution is cleared once the run completes.
    assert capability.resolved is None


def _remote_prompt_config(
    name: str = 'prompt__remote_slug', value: str = 'You are the PRODUCTION prompt.'
) -> VariablesConfig:
    return VariablesConfig(
        variables={
            name: VariableConfig(
                name=name,
                labels={'production': LabeledValue(version=2, serialized_value=json.dumps(value))},
                rollout=Rollout(labels={'production': 1.0}),
                overrides=[],
            )
        }
    )


async def test_provider_backed_resolution_uses_remote_value_and_label(capfire: CaptureLogfire) -> None:
    with _variables_provider_configured(capfire, _remote_prompt_config()):
        agent = Agent(TestModel(), capabilities=[ManagedPrompt('remote_slug', default='fallback', label='production')])

        result = await agent.run('hello')

    # The remote value -- not the code default -- backs the instructions.
    assert instructions_seen(result.all_messages()) == ['You are the PRODUCTION prompt.']

    spans = capfire.exporter.exported_spans_as_dict()
    resolution = next(s for s in spans if s['attributes'].get('logfire.msg') == 'Resolve variable prompt__remote_slug')
    assert resolution['attributes']['reason'] == 'resolved'
    assert resolution['attributes']['value'] == '"You are the PRODUCTION prompt."'
    assert resolution['attributes']['label'] == 'production'


async def test_provider_backed_resolution_tags_v1_instrumentation_spans(capfire: CaptureLogfire) -> None:
    with _variables_provider_configured(capfire, _remote_prompt_config()):
        agent = Agent(
            TestModel(),
            capabilities=[ManagedPrompt('remote_slug', default='fallback', label='production'), Instrumentation()],
        )

        await agent.run('hello')

    spans = capfire.exporter.exported_spans_as_dict()
    # Child spans are tagged with the resolved label via baggage.
    tagged = {s['name'] for s in spans if s['attributes'].get('logfire.variables.prompt__remote_slug') == 'production'}
    assert {'invoke_agent agent', 'chat test'} <= tagged


def test_logfire_instance_with_prebuilt_variable_warns() -> None:
    var = logfire.var(name='prompt__instance_conflict', type=str, default=DEFAULT)
    with pytest.warns(UserWarning, match='is ignored when `name` is a `Variable`'):
        ManagedPrompt(var, logfire_instance=logfire.DEFAULT_LOGFIRE_INSTANCE)


def test_default_with_prebuilt_variable_warns() -> None:
    var = logfire.var(name='prompt__default_conflict', type=str, default=DEFAULT)
    with pytest.warns(UserWarning, match='`default` is ignored when `name` is a `Variable`') as record:
        ManagedPrompt(var, default='Ignored.')
    # The warning points at the caller, not at the dataclass `__init__` or the capability's internals.
    assert record[0].filename == __file__


def test_prefixed_name_warning_points_at_caller() -> None:
    with pytest.warns(UserWarning, match='prefix is added automatically') as record:
        ManagedPrompt('prompt__caller_location', default=DEFAULT)
    assert record[0].filename == __file__


@dataclass
class NameDeps:
    name: str


async def test_invalid_remote_template_falls_back_to_default(capfire: CaptureLogfire) -> None:
    config = _remote_prompt_config('prompt__broken_template', 'Hello {{#if name}}')
    with _variables_provider_configured(capfire, config):
        capability: ManagedPrompt[NameDeps] = ManagedPrompt(
            'broken_template', default='Hello {{name}}!', label='production', render_template=True
        )
        agent = Agent(TestModel(), deps_type=NameDeps, capabilities=[capability])
        seen: list[tuple[str | None, type[Exception] | None, dict[str, Any]]] = []

        @agent.tool_plain
        def inspect() -> str:
            resolved = capability.resolved
            assert resolved is not None
            error = type(resolved.exception) if resolved.exception is not None else None
            seen.append((resolved.label, error, dict(logfire.get_baggage())))
            return 'ok'

        with pytest.warns(RuntimeWarning, match=r"'prompt__broken_template' \(label 'production', version 2\)"):
            result = await agent.run('hi', deps=NameDeps(name='Alice'))

    assert instructions_seen(result.all_messages()) == ['Hello Alice!', 'Hello Alice!']
    # The run is credited to the code default that ran, not to the remote version that failed.
    assert seen == [(None, HandlebarsParseError, {'logfire.variables.prompt__broken_template': '<code_default>'})]
    [log] = [s for s in capfire.exporter.exported_spans_as_dict() if s['attributes'].get('logfire.level_num') == 13]
    assert log['attributes']['variable'] == 'prompt__broken_template'
    assert log['attributes']['label'] == 'production'
    assert log['attributes']['version'] == 2
    assert log['attributes']['logfire.msg'] == (
        'Managed prompt prompt__broken_template (label production, version 2) is not a valid template; '
        'using the code default'
    )
    assert [e['name'] for e in log['events']] == ['exception']


async def test_invalid_remote_template_falls_back_to_callable_default(capfire: CaptureLogfire) -> None:
    config = _remote_prompt_config('prompt__broken_callable', 'Hello {{#if name}}')
    with _variables_provider_configured(capfire, config):

        def default_prompt(targeting_key: str | None, attributes: Mapping[str, Any] | None) -> str:
            # Valid only with Logfire's merged targeting context, which adds the resource attributes.
            return 'Hi {{name}}.' if attributes and 'service.name' in attributes else 'Hi {{#if name}}'

        var = logfire.var(name='prompt__broken_callable', type=str, default=default_prompt)
        agent = Agent(
            TestModel(),
            deps_type=NameDeps,
            capabilities=[ManagedPrompt[NameDeps](var, label='production', render_template=True)],
        )

        with pytest.warns(RuntimeWarning, match='is not a valid template'):
            result = await agent.run('hi', deps=NameDeps(name='Bob'))

    assert instructions_seen(result.all_messages()) == ['Hi Bob.']


async def test_invalid_remote_and_default_templates_raise_without_fallback_warning(capfire: CaptureLogfire) -> None:
    config = _remote_prompt_config('prompt__both_broken', 'Hello {{#if name}}')
    with _variables_provider_configured(capfire, config):
        capability: ManagedPrompt[NameDeps] = ManagedPrompt(
            'both_broken', default='Hi {{#each name}}', label='production', render_template=True
        )
        agent = Agent(TestModel(), deps_type=NameDeps, capabilities=[capability])

        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            with pytest.raises(HandlebarsParseError):
                await agent.run('hi', deps=NameDeps(name='Alice'))


async def test_invalid_default_template_raises() -> None:
    capability: ManagedPrompt[NameDeps] = ManagedPrompt(
        'broken_default', default='Hello {{#if name}}', render_template=True
    )
    agent = Agent(TestModel(), deps_type=NameDeps, capabilities=[capability])

    with pytest.raises(HandlebarsParseError):
        await agent.run('hi', deps=NameDeps(name='Alice'))


async def test_concurrent_runs_render_their_own_deps() -> None:
    capability: ManagedPrompt[NameDeps] = ManagedPrompt('concurrent_slug', default='Hi {{name}}', render_template=True)
    agent = Agent(TestModel(), deps_type=NameDeps, capabilities=[capability])

    results = await asyncio.gather(*(agent.run('hi', deps=NameDeps(name=str(i))) for i in range(10)))

    assert [instructions_seen(r.all_messages()) for r in results] == [[f'Hi {i}'] for i in range(10)]


async def test_iter_and_run_stream_resolve() -> None:
    capability = ManagedPrompt('iter_stream_slug', default=DEFAULT)
    agent = Agent(TestModel(), capabilities=[capability])

    async with agent.iter('hi') as run:
        async for _ in run:
            pass
    assert run.result is not None
    assert instructions_seen(run.result.all_messages()) == [DEFAULT]

    async with agent.run_stream('hi') as stream:
        await stream.get_output()
    assert instructions_seen(stream.all_messages()) == [DEFAULT]
    assert capability.resolved is None


async def test_a_durable_run_records_the_resolution() -> None:
    """Under a durable engine the resolution is a durable operation, which the engine records (#18128)."""
    capability = ManagedPrompt('durable_slug', default=DEFAULT)
    agent = Agent(TestModel(), name='prompted', capabilities=[capability, RecordingDurability()])

    result = await agent.run('hello')

    assert instructions_seen(result.all_messages()) == [DEFAULT]
    bound = RecordingDurability.from_agent(agent)
    assert bound is not None
    operation = 'prompted__capability__managed-prompt-durable_slug.resolve'
    recorded = [value for name, value in bound.results if name == operation]
    assert recorded == [
        IsPartialDict(value={'value': DEFAULT, 'label': None, 'version': None, 'reason': 'code_default'})
    ]


async def test_a_replayed_durable_run_reuses_the_recorded_resolution() -> None:
    """A replay takes the recorded prompt version, not whatever resolving again would pick now (#18128)."""
    capability = ManagedPrompt('replayed_slug', default=DEFAULT)
    recorded = {'value': 'The recorded prompt.', 'label': 'production', 'version': 3, 'reason': 'resolved'}
    durability = RecordingDurability(
        journal={'prompted__capability__managed-prompt-replayed_slug.resolve': {'value': recorded, 'usage_delta': {}}}
    )
    agent = Agent(TestModel(), name='prompted', capabilities=[capability, durability])
    seen: list[tuple[str | None, int | None, str]] = []

    @agent.tool_plain
    def grab() -> str:
        resolved = capability.resolved
        assert resolved is not None
        seen.append((resolved.label, resolved.version, resolved.reason))
        return 'ok'

    # Resolving again would now give another version.
    with capability._variable.override('A newer prompt.'):  # pyright: ignore[reportPrivateUsage]
        result = await agent.run('hello')

    assert instructions_seen(result.all_messages()) == ['The recorded prompt.', 'The recorded prompt.']
    assert seen == [('production', 3, 'resolved')]


async def test_a_durable_resolution_gets_the_label_targeting_key_and_attributes() -> None:
    """The recorded resolution resolves with the same inputs as a plain run."""
    capability = ManagedPrompt(
        'durable_targeting_slug',
        default=DEFAULT,
        label='production',
        targeting_key=lambda ctx: f'run:{ctx.run_step}',
        attributes=lambda ctx: {'tier': 'enterprise'},
    )
    agent = Agent(TestModel(), name='prompted', capabilities=[capability, RecordingDurability()])

    with patch.object(capability._variable, 'get', wraps=capability._variable.get) as spy:  # pyright: ignore[reportPrivateUsage]
        await agent.run('hello')

    spy.assert_called_once_with(targeting_key='run:0', attributes={'tier': 'enterprise'}, label='production')
    bound = RecordingDurability.from_agent(agent)
    assert bound is not None
    operation = 'prompted__capability__managed-prompt-durable_targeting_slug.resolve'
    assert [name for name, _ in bound.results if name == operation] == [operation]


class _RecordedBeforeResolveDurability(RecordingDurability):
    """Replays a run recorded before the resolution was a durable operation, recording each patch it's asked."""

    async def _patched(self, patch_id: str) -> bool:
        self.calls.append(('patch', (patch_id,)))
        return False


async def test_a_durable_run_recorded_before_the_resolve_operation_resolves_inline() -> None:
    """Its replay resolves the variable inline, scheduling no `resolve` operation its history doesn't have."""
    capability = ManagedPrompt('inline_slug', default=DEFAULT)
    # Declared, so the run asks it before the `for_run` gather, at the same point on every execution.
    assert capability.durable_traits().replay_patches == ('pydantic_ai_harness.managed_prompt.durable_resolve',)
    agent = Agent(TestModel(), name='prompted', capabilities=[capability, _RecordedBeforeResolveDurability()])

    with capability._variable.override('The live prompt.'):  # pyright: ignore[reportPrivateUsage]
        result = await agent.run('hello')

    assert instructions_seen(result.all_messages()) == ['The live prompt.']
    bound = RecordingDurability.from_agent(agent)
    assert bound is not None
    assert ('patch', ('pydantic_ai_harness.managed_prompt.durable_resolve',)) in bound.calls
    assert [name for name, _ in bound.results if name.endswith('.resolve')] == []
