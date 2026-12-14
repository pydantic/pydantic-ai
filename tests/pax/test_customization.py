"""Pax lists its docs as one deferred capability, then reads them only on demand."""

import inspect
from collections.abc import AsyncIterator
from importlib.resources import files
from io import StringIO
from pathlib import Path
from typing import Literal, cast
from unittest.mock import patch

import pytest
from pydantic import BaseModel
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, LocalWorkspace, WindowsWorkspace
from pydantic_ai.messages import (
    InstructionDeltaPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.repo_context import RepoContext
from pydantic_ai_pax import Session
from pydantic_ai_pax.app import create_agent
from pydantic_ai_pax.builtin_plugins.repo_context import RepoContextPlugin
from pydantic_ai_pax.config.builtins import DEFAULT_PLUGINS
from pydantic_ai_pax.customization import customization_guide
from pydantic_ai_pax.pax_docs import CAPABILITY_ID, PaxDocs
from pydantic_ai_pax.plugins import Plugin, PluginHost, load_plugin

DOC_TOOLS = {'search_pax_docs', 'read_pax_docs'}
CATALOG_LINE = f'- {CAPABILITY_ID}: Use when asked to customize Pax itself'


@pytest.mark.parametrize('supported', [True, False])
async def test_workspace_defaults_follow_platform_support(supported: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('pydantic_ai_pax.runtime.session.sys.platform', 'linux' if supported else 'win32')
    monkeypatch.setenv('OPENAI_API_KEY', 'held-back')
    monkeypatch.setenv('DEEPINFRA_API_KEY', 'held-back')
    monkeypatch.setenv('CLAI_USER_VARIABLE', 'forwarded')
    agent = Agent(TestModel(custom_output_text='hello'), deps_type=type(None))
    session = Session(agent, deps=None)
    with patch.object(agent, 'run', wraps=agent.run) as run:
        await session.prompt('hello')

    call = run.call_args
    assert call is not None
    capabilities = call.kwargs['capabilities']
    # Last, so a sandbox plugin listed earlier supplies the workspace instead.
    workspace = capabilities[-1]
    # On Windows, a `WindowsWorkspace`: the `LocalWorkspace` for Windows.
    assert isinstance(workspace, LocalWorkspace)
    assert isinstance(workspace, WindowsWorkspace) is not supported
    assert workspace.working_dir == session.workspace
    assert workspace.env is not None
    assert workspace.env['CLAI_USER_VARIABLE'] == 'forwarded'
    assert 'OPENAI_API_KEY' not in workspace.env
    assert 'DEEPINFRA_API_KEY' not in workspace.env

    loaded = load_plugin(RepoContextPlugin, PluginHost[None](name='repo_context', console=Console(), settings={}))
    if not supported:
        assert loaded.capabilities == ()
        return
    # A plain capability function: core asks the workspace it might supply before any `for_run`.
    factory, _sentences = loaded.capabilities
    assert not isinstance(factory, AbstractCapability)
    capability = factory(RunContext(deps=None, model=TestModel(), usage=RunUsage()))
    assert inspect.isawaitable(capability)
    assert isinstance(await capability, RepoContext)


def tool_returns(messages: list[ModelMessage]) -> list[object]:
    return [
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name in {'read_pax_docs', 'read_clai_docs'}
    ]


async def test_default_agent_lists_docs_without_reading_them(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_read(*args: object, **kwargs: object) -> str:
        raise AssertionError('Docs must not be read until requested')  # pragma: no cover

    monkeypatch.setattr('pydantic_ai_pax.pax_docs.files', unexpected_read)
    agent = create_agent()
    model = TestModel(call_tools=[], custom_output_text='hello')
    with agent.override(model=model):
        result = await Session(agent, deps=None).prompt('hello')
    assert result.output == 'hello'
    params = model.last_model_request_parameters
    assert params is not None
    assert [tool.name for tool in params.declared_function_tools] == ['load_capability']
    assert {tool.name for tool in params.function_tools if tool.defer_loading} == DOC_TOOLS
    instructions = '\n'.join(part.content for part in params.instruction_parts or ())
    assert 'clai_customization' not in instructions
    assert CATALOG_LINE in instructions
    assert '# Customizing Pax' not in instructions
    assert 'search_pax_docs' not in instructions


async def test_default_agent_loads_docs_then_reads_guide(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Load the one catalog entry, then read the guide from the installed package."""
    monkeypatch.chdir(tmp_path)
    seen: list[list[str]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        tools = [tool.name for tool in info.function_tools]
        seen.append(tools)
        if len(seen) == 1:
            assert tools == ['load_capability']
            yield {0: DeltaToolCall(name='load_capability', json_args=f'{{"id": "{CAPABILITY_ID}"}}')}
        elif len(seen) == 2:
            assert DOC_TOOLS <= set(tools)
            yield {0: DeltaToolCall(name='read_pax_docs', json_args='{"path": "customization"}')}
        else:
            yield 'guide loaded'

    agent = create_agent()
    with agent.override(model=FunctionModel(stream_function=stream)):
        result = await Session(agent, deps=None).prompt('How do I customize Pax menus and providers?')
    assert result.output == 'guide loaded'
    guide = files('pydantic_ai_pax').joinpath('customization.md').read_text(encoding='utf-8')
    assert tool_returns(result.all_messages()) == [guide]
    assert len(seen) == 3
    for section in (
        'Create and install a plugin',
        'Hooks, tools and settings',
        'CLI UX and rendering',
        'Custom TUI menus',
        'Custom models and providers',
        'Test and verify',
    ):
        assert f'## {section}' in guide


@pytest.mark.parametrize('resume_on', ['custom agent', 'default agent'])
async def test_custom_agent_can_opt_in_with_the_former_name(
    resume_on: Literal['custom agent', 'default agent'],
) -> None:
    """A history that loaded `clai_customization` resumes with its tools on that agent and on the default one."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tools = {tool.name for tool in info.function_tools}
        if len(messages) == 1:
            assert tools == {'load_capability'}
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'clai_customization'})])
        if len(messages) == 3:
            assert {'read_clai_docs', 'search_clai_docs'} <= tools
            return ModelResponse(parts=[ToolCallPart('read_clai_docs', {'path': 'customization'})])
        return ModelResponse(parts=[TextPart('guide loaded')])

    agent = Agent(FunctionModel(respond), deps_type=type(None), capabilities=[customization_guide()])
    result = await agent.run('Help me write a plugin')
    guide = tool_returns(result.all_messages())
    assert len(guide) == 1 and isinstance(guide[0], str)
    assert '## Create and install a plugin' in guide[0]

    def resume(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == len(result.all_messages()) + 1:
            assert 'read_clai_docs' in {tool.name for tool in info.function_tools}
            return ModelResponse(parts=[ToolCallPart('read_clai_docs', {'path': 'customization'})])
        return ModelResponse(parts=[TextPart('resumed')])

    resuming = agent if resume_on == 'custom agent' else create_agent()
    resumed = await resuming.run('Read it again', model=FunctionModel(resume), message_history=result.all_messages())
    assert tool_returns(resumed.new_messages()) == guide


@pytest.mark.parametrize(
    ('tool_name', 'arguments'),
    [
        ('read_pax_docs', {'path': 'reference#saved-api-keys'}),
        ('search_pax_docs', {'query': 'saved api keys'}),
    ],
)
async def test_docs_tools_retry_unexpected_arguments(tool_name: str, arguments: dict[str, str]) -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': CAPABILITY_ID})])
        tools = {tool.name: tool for tool in info.function_tools}
        assert tools[tool_name].parameters_json_schema['additionalProperties'] is False
        if len(messages) == 3:
            return ModelResponse(parts=[ToolCallPart(tool_name, {**arguments, 'extra': 'wrong'})])
        if len(messages) == 5:
            [retried] = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
            assert retried.outcome == 'retried'
            assert retried.retry is not None and retried.retry.cause == 'validation_error'
            return ModelResponse(parts=[ToolCallPart(tool_name, arguments)])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(respond), deps_type=type(None), capabilities=[PaxDocs()])
    result = await agent.run('Read the docs')
    returns = [
        part
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == tool_name and part.outcome == 'success'
    ]
    assert len(returns) == 1
    assert result.output == 'done'


async def test_loading_docs_does_not_read_docs_or_inject_the_guide(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_read(*args: object, **kwargs: object) -> str:
        raise AssertionError('Loading the capability must not read any docs')  # pragma: no cover

    monkeypatch.setattr('pydantic_ai_pax.pax_docs.files', unexpected_read)

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': CAPABILITY_ID})])
        assert DOC_TOOLS <= {tool.name for tool in info.function_tools}
        return ModelResponse(parts=[TextPart('loaded')])

    result = await Agent(FunctionModel(respond), deps_type=type(None), capabilities=[PaxDocs()]).run('Load docs')
    [loaded] = [
        part for message in result.all_messages() for part in message.parts if isinstance(part, InstructionDeltaPart)
    ]
    assert str(loaded.id) == 'capability:pax_customization'
    assert loaded.content is not None
    assert 'search_pax_docs' in loaded.content and 'read_pax_docs' in loaded.content
    assert '# Customizing Pax' not in loaded.content


def test_guide_names_the_built_in_coder_as_it_ships() -> None:
    """Guards the shipped guide's text against the built-in declaration; no model is called, so not a VCR test."""
    guide = files('pydantic_ai_pax').joinpath('customization.md').read_text(encoding='utf-8')
    [coder] = [plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'coder']
    assert f'{coder.factory} (built-in)' in guide
    assert '/plugins add coder pydantic_ai_harness' not in guide


async def test_guide_concise_example_reads_through_the_workspace(tmp_path: Path) -> None:
    """The guide's `Concise` plugin example runs and reads through `ctx.workspace`."""
    guide = files('pydantic_ai_pax').joinpath('customization.md').read_text(encoding='utf-8')
    code = (
        guide.split('class Concise(', 1)[0].rsplit('```python\n', 1)[1]
        + 'class Concise('
        + guide.split('class Concise(', 1)[1].split('```', 1)[0]
    )
    namespace: dict[str, object] = {}
    exec(code, namespace)
    plugin_class = namespace['Concise']
    assert isinstance(plugin_class, type) and issubclass(plugin_class, Plugin)
    # `issubclass` cannot narrow `Plugin`'s generic parameters at runtime.
    concise = cast(type[Plugin[BaseModel, None]], plugin_class)

    (tmp_path / 'notes.txt').write_text('one\ntwo\nthree\n')
    loaded = load_plugin(concise, PluginHost[None](name='concise', console=Console(file=StringIO()), settings={}))

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('line_count', {'path': 'notes.txt'})])
        if len(messages) == 3:
            return ModelResponse(parts=[ToolCallPart('line_count', {'path': 'missing.txt'})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(respond),
        deps_type=type(None),
        capabilities=[*loaded.capabilities, LocalWorkspace(tmp_path)],
    )
    result = await agent.run('Count lines')
    returns = [
        part
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]
    assert [(part.outcome, part.content) for part in returns] == [
        ('success', 3),
        ('retried', 'missing.txt does not exist.'),
    ]
