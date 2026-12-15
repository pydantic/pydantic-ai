"""`open_stock_agent`: Pax's stock agent run from code, apart from the user's saved Pax configuration.

The agent is driven by `FunctionModel` and `TestModel`: what is under test is how Pax assembles the
agent, not what a provider returns.
"""

from collections.abc import AsyncIterator
from contextlib import nullcontext
from pathlib import Path

import pytest
from inline_snapshot import snapshot
from pydantic import JsonValue

from pydantic_ai import DeferredToolRequests
from pydantic_ai.capabilities import Capability, LocalWorkspace, Thinking
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ToolReturnPart, UserPromptPart
from pydantic_ai.models import Model, override_allow_model_requests
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.openai_codex import OpenAICodexModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.providers.openai_codex import OpenAICodexProvider
from pydantic_ai.settings import ModelSettings
from pydantic_ai_harness.guardrails import GuardrailResult, ToolCallInfo, ToolGuardrail
from pydantic_ai_pax import open_stock_agent
from pydantic_ai_pax.app import create_stock_agent
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models.resolver import ModelResolver
from pydantic_ai_pax.plugins.loader import PluginSettingsError
from pydantic_ai_pax.runtime import stock_agent
from pydantic_ai_pax.runtime.stock_agent import open_configured_stock_agent
from tests.pax.function_models import EnteredModel


def _answered(messages: list[ModelMessage]) -> str | None:
    """The tool result the model asked for, once it is back."""
    returned = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
    return str(returned[0].content) if returned else None


@pytest.mark.parametrize('sandboxed', [False, True])
async def test_tools_and_instructions_come_from_the_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sandboxed: bool
) -> None:
    """The given `workspace`, or the one a host capability supplies; never the working directory."""
    for name in ('checkout', 'sandbox', 'elsewhere'):
        (tmp_path / name).mkdir()
        (tmp_path / name / 'AGENTS.md').write_text(f'Rules from the {name}.')
        (tmp_path / name / 'notes.txt').write_text(f'Notes from the {name}.')
    monkeypatch.chdir(tmp_path / 'elsewhere')
    instructions: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if (answer := _answered(messages)) is not None:
            yield answer
            return
        instructions.append(info.instructions or '')
        yield {0: DeltaToolCall(name='read_file', json_args='{"path": "notes.txt"}', tool_call_id='read')}

    async with open_stock_agent(
        workspace=str(tmp_path / 'checkout'),
        model=FunctionModel(stream_function=stream),
        capabilities=[LocalWorkspace[None](tmp_path / 'sandbox', id='sandbox')] if sandboxed else [],
    ) as agent:
        result = await agent.run('Read notes.txt')
    root = 'sandbox' if sandboxed else 'checkout'
    assert f'Notes from the {root}.' in result.output
    assert f'Rules from the {root}.' in instructions[0]


async def test_skills_come_from_the_workspaces_repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Skills at the root of the repository `workspace` is in reach the model, wherever the process runs."""
    repository = tmp_path / 'repository'
    (repository / '.git').mkdir(parents=True)
    (repository / 'package').mkdir()
    skill = repository / '.agents' / 'skills' / 'release'
    skill.mkdir(parents=True)
    (skill / 'SKILL.md').write_text('---\ndescription: Release from the repository.\n---\n\nRelease it.\n')
    (tmp_path / 'elsewhere').mkdir()
    monkeypatch.chdir(tmp_path / 'elsewhere')
    model = TestModel(call_tools=[], custom_output_text='done')
    async with open_stock_agent(workspace=repository / 'package', model=model) as agent:
        await agent.run('hello')
    parameters = model.last_model_request_parameters
    assert parameters is not None
    assert 'release: Release from the repository.' in '\n'.join(
        part.content for part in parameters.instruction_parts or ()
    )


@pytest.mark.parametrize(
    'coder, delegates, disk_agents, task_tools',
    [
        ({}, True, True, False),
        ({'agent_folders': []}, True, False, False),
        ({'sub_agents': False}, False, False, False),
        # Task control is the application's to turn on, unlike in the CLI.
        ({'task_control': True}, True, True, True),
        ({'sub_agents': False, 'task_control': True}, False, False, False),
    ],
)
async def test_plugin_settings_override_the_stock_coder(
    tmp_path: Path, coder: dict[str, JsonValue], delegates: bool, disk_agents: bool, task_tools: bool
) -> None:
    # The stock `agent_folders` reads personal agents from the home directory, which conftest isolates.
    personal = tmp_path / 'home' / '.claude' / 'agents'
    personal.mkdir(parents=True)
    (personal / 'reviewer.md').write_text('---\nname: reviewer\ndescription: Reviews diffs\n---\nReview the diff.')
    model = TestModel(call_tools=[], custom_output_text='done')
    async with open_stock_agent(workspace=tmp_path, model=model, plugin_settings={'coder': coder}) as agent:
        await agent.run('hello')
    parameters = model.last_model_request_parameters
    assert parameters is not None
    tools = {tool.name for tool in parameters.function_tools}
    instructions = '\n'.join(part.content for part in parameters.instruction_parts or ())
    assert 'read_file' in tools
    assert 'load_capability' not in tools
    assert ('delegate_task' in tools) is delegates
    assert ('list_tasks' in tools) is task_tools
    assert ('Reviews diffs' in instructions) is disk_agents


async def test_only_the_coding_loop_is_eager(tmp_path: Path) -> None:
    """Everything else, starting with the Pax docs capability, is one catalog line until the model loads it."""
    seen: list[AgentInfo] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        seen.append(info)
        if len(seen) == 1:
            yield {0: DeltaToolCall(name='list_files', json_args='{}')}
        else:
            yield 'done'

    # The CLI adds the docs capability to this stock set, as `create_stock_agent` does.
    async with open_stock_agent(
        workspace=tmp_path,
        model=FunctionModel(stream_function=stream),
        capabilities=[create_stock_agent().root_capability],
    ) as agent:
        await agent.run('hello')
    first, second = seen
    assert sorted(tool.name for tool in first.function_tools) == snapshot(
        ['delegate_task', 'edit_file', 'grep', 'list_files', 'load_capability', 'read_file', 'shell', 'write_file']
    )
    catalog = [
        part.content
        for part in first.model_request_parameters.instruction_parts or ()
        if 'capability:deferred_capabilities' in part.content
    ]
    assert len(catalog) == 1
    assert 'clai_customization' not in catalog[0]
    assert '- pax_customization: Use when asked to customize Pax itself' in catalog[0]
    assert catalog == [
        part.content
        for part in second.model_request_parameters.instruction_parts or ()
        if 'capability:deferred_capabilities' in part.content
    ]


async def test_plugin_settings_are_validated(tmp_path: Path) -> None:
    with pytest.raises(UserError, match="configures only 'compaction', 'coder', 'repo_context', not 'mcp'"):
        async with open_stock_agent(workspace=tmp_path, plugin_settings={'mcp': {}}):
            pass  # pragma: no cover
    with pytest.raises(PluginSettingsError, match="Plugin 'coder'"):
        async with open_stock_agent(workspace=tmp_path, plugin_settings={'coder': {'sub_agents': 'yes'}}):
            pass  # pragma: no cover


async def test_saved_configuration_does_not_apply(tmp_path: Path) -> None:
    # The user's own settings database: conftest points `XDG_CONFIG_HOME` into `tmp_path`.
    store = SettingsStore()
    store.save_plugin(PluginSettings(id='coder', factory='pydantic_ai_pax.builtin_plugins.coder', enabled=False))
    store.plugins_dir.mkdir()
    (store.plugins_dir / 'extra.py').write_text(
        'from pydantic_ai.capabilities import Capability\n'
        'from pydantic_ai_pax.plugins import Plugin\n'
        'class Extra(Plugin):\n'
        '    def get_capabilities(self):\n'
        "        return (Capability(instructions='Saved drop-in.'),)\n"
    )
    saved = sorted(store.path.parent.rglob('*'))
    model = TestModel(call_tools=[], custom_output_text='done')
    async with open_stock_agent(workspace=tmp_path, model=model) as agent:
        await agent.run('hello')
    parameters = model.last_model_request_parameters
    assert parameters is not None
    assert 'read_file' in {tool.name for tool in parameters.function_tools}
    assert 'Saved drop-in.' not in '\n'.join(part.content for part in parameters.instruction_parts or ())
    assert sorted(store.path.parent.rglob('*')) == saved


async def test_capabilities_reach_delegated_tasks(tmp_path: Path) -> None:
    tools: dict[str, set[str]] = {}

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if (answer := _answered(messages)) is not None:
            yield answer
            return
        prompt = next(part.content for part in messages[0].parts if isinstance(part, UserPromptPart))
        caller = 'parent' if prompt == 'parent' else 'child'
        tools[caller] = {tool.name for tool in info.function_tools}
        if caller == 'parent':
            yield {
                0: DeltaToolCall(
                    name='delegate_task', json_args='{"agent_name": "self", "task": "child"}', tool_call_id='delegate'
                )
            }
        else:
            yield 'child done'

    host = Capability[None]()

    @host.tool_plain
    def lookup() -> str:
        """Look something up for the host."""
        return 'found'  # pragma: no cover

    async with open_stock_agent(
        workspace=tmp_path, model=FunctionModel(stream_function=stream), capabilities=[host]
    ) as agent:
        result = await agent.run('parent')
    assert result.output == 'child done'
    assert 'lookup' in tools['parent']
    assert 'lookup' in tools['child']


async def test_resolved_models_are_entered_and_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A model Pax builds for a name is entered once for the agent's runs and closed with it.

    Not a VCR test: a cassette records the requests sent, not whether the model was entered and closed.
    """
    built: list[EnteredModel] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'done'

    async def resolve(self: object, name: str) -> Model:
        built.append(EnteredModel(stream_function=stream, model_name=name))
        return built[-1]

    monkeypatch.setattr(ModelResolver, 'resolve', resolve)
    async with open_stock_agent(workspace=tmp_path, model='anthropic:claude-sonnet-4-6') as agent:
        await agent.run('hello')
        await agent.run('hello')
        assert [(model.entered, model.open) for model in built] == [(1, 1)]
    assert [(model.entered, model.open) for model in built] == [(1, 0)]


async def test_model_names_resolve_through_clai(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    requests: list[tuple[str, ModelSettings]] = []

    async def resolve(self: object, name: str) -> Model | str:
        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            requests.append((name, ModelSettings(**(info.model_settings or {}))))
            yield 'done'

        return FunctionModel(stream_function=stream, model_name=name)

    monkeypatch.setattr(ModelResolver, 'resolve', resolve)
    # A setting saved for the CLI's runs on this model stays out.
    SettingsStore().save_model_settings('anthropic:claude-sonnet-4-6', {'temperature': 0.5})
    async with open_stock_agent(workspace=tmp_path, model='anthropic:claude-sonnet-4-6') as agent:
        await agent.run('hello')
        await agent.run('hello', model='openai:gpt-6')
    assert requests == snapshot(
        [
            ('anthropic:claude-sonnet-4-6', {}),
            (
                'openai:gpt-6',
                {
                    'service_tier': 'default',
                    'openai_reasoning_effort': 'medium',
                    'openai_reasoning_context': 'all_turns',
                    'openai_reasoning_mode': 'standard',
                    'openai_reasoning_summary': 'detailed',
                    'openai_text_verbosity': 'low',
                },
            ),
        ]
    )


@pytest.mark.parametrize('fail', [False, True])
async def test_plugins_get_their_settings_and_close_on_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: bool
) -> None:
    log = tmp_path / 'lifecycle'
    plugin = tmp_path / 'lifecycle_probe.py'
    plugin.write_text(
        'from pathlib import Path\n'
        'from pydantic import BaseModel\n'
        'from pydantic_ai_pax.plugins import Plugin\n'
        'def record(text, *, after=False):\n'
        f'    log = Path({str(log)!r})\n'
        "    log.write_text((log.read_text() + ':' if after else '') + text)\n"
        'class Options(BaseModel):\n'
        "    greeting: str = 'default'\n"
        "    target: str = 'default'\n"
        'class Lifecycle(Plugin[Options]):\n'
        '    async def on_session_start(self, event):\n'
        "        record(self.settings.greeting + ' ' + self.settings.target)\n"
        '    async def on_session_end(self, event):\n'
        '        record(event.reason, after=True)\n'
    )
    stock = PluginSettings(
        id='compaction', factory='lifecycle_probe', path=str(plugin), settings={'greeting': 'stock', 'target': 'stock'}
    )
    monkeypatch.setattr(stock_agent, 'STOCK_PLUGINS', (stock,))
    with pytest.raises(RuntimeError, match='host failed') if fail else nullcontext():
        async with open_stock_agent(workspace=tmp_path, plugin_settings={'compaction': {'target': 'host'}}):
            assert log.read_text() == 'stock host'
            if fail:
                raise RuntimeError('host failed')
    assert log.read_text() == f'stock host:{"error" if fail else "exit"}'


async def test_approval_gated_host_configuration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A host's own model name, thinking, and a guardrail that defers `shell` for approval, as over ACP.

    Delegation and disk agents are off; the approved command runs without the host's LLM credentials.
    """
    monkeypatch.setenv('PYDANTIC_AI_GATEWAY_API_KEY', 'gateway-secret')
    monkeypatch.setenv('HOST_VARIABLE', 'forwarded')
    requests: list[tuple[str, ModelSettings, set[str]]] = []

    async def resolve(self: object, name: str) -> Model | str:
        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
            if (answer := _answered(messages)) is not None:
                yield answer
                return
            settings = ModelSettings(**(info.model_settings or {}))
            settings['thinking'] = info.model_request_parameters.thinking or False
            requests.append((name, settings, {tool.name for tool in info.function_tools}))
            yield {0: DeltaToolCall(name='shell', json_args='{"command": "env"}', tool_call_id='env')}

        return FunctionModel(stream_function=stream, model_name=name, profile=ModelProfile(supports_thinking=True))

    def ask_first(call: ToolCallInfo) -> GuardrailResult:
        return GuardrailResult.approve() if call.name == 'shell' else GuardrailResult.allow()

    monkeypatch.setattr(ModelResolver, 'resolve', resolve)
    async with open_stock_agent(
        workspace=tmp_path,
        model='gateway/anthropic:claude-opus-5-5',
        capabilities=[Thinking(effort='high'), ToolGuardrail(guard=ask_first)],
        plugin_settings={'coder': {'sub_agents': False, 'agent_folders': []}},
    ) as agent:
        paused = await agent.run('Print the environment.', output_type=[str, DeferredToolRequests])
        assert isinstance(paused.output, DeferredToolRequests)
        assert [call.tool_name for call in paused.output.approvals] == ['shell']
        result = await agent.run(
            message_history=paused.all_messages(),
            deferred_tool_results=paused.output.build_results(approve_all=True),
            output_type=[str, DeferredToolRequests],
        )
    [(name, settings, tools)] = requests
    assert name == 'gateway/anthropic:claude-opus-5-5'
    assert settings == snapshot({'thinking': 'high'})
    assert 'delegate_task' not in tools
    assert isinstance(result.output, str)
    assert 'HOST_VARIABLE=forwarded' in result.output
    assert 'gateway-secret' not in result.output


async def test_stock_agent_and_self_delegate_load_user_global_instructions(tmp_path: Path) -> None:
    """`open_stock_agent` defaults host user-global files off; opting in loads them on the agent and `self` once."""
    claude = Path.home() / '.claude' / 'CLAUDE.md'
    claude.parent.mkdir(parents=True, exist_ok=True)
    claude.write_text('Global rule: skip heavy local runs.\n')

    workspace = tmp_path / 'project'
    workspace.mkdir()
    (workspace / 'AGENTS.md').write_text('Repo rule: use uv.\n')

    # By default, `open_stock_agent` does not read host user-global instruction files.
    default_model = TestModel(call_tools=[], custom_output_text='done')
    async with open_stock_agent(workspace=workspace, model=default_model) as agent:
        await agent.run('hello')
    assert default_model.last_model_request_parameters is not None
    default_text = '\n'.join(
        part.content for part in default_model.last_model_request_parameters.instruction_parts or ()
    )
    assert 'Global rule: skip heavy local runs.' not in default_text
    assert 'Repo rule: use uv.' in default_text

    # Opting in loads user-global files before repository instructions on both the agent and its `self` delegate.
    seen_parent: list[str] = []
    seen_self: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        instructions = info.instructions or ''
        prompts = [
            part.content
            for msg in messages
            for part in msg.parts
            if isinstance(part, UserPromptPart) and isinstance(part.content, str)
        ]
        if prompts == ['self work']:
            seen_self.append(instructions)
            yield 'self ok'
            return
        if _answered(messages) is not None:
            yield 'all done'
            return
        seen_parent.append(instructions)
        yield {
            0: DeltaToolCall(
                name='delegate_task', json_args='{"agent_name": "self", "task": "self work"}', tool_call_id='d1'
            ),
        }

    async with open_stock_agent(
        workspace=workspace,
        model=FunctionModel(stream_function=stream),
        plugin_settings={'repo_context': {'global_files': True}},
    ) as agent:
        await agent.run('start')

    assert seen_parent[0].index('Global rule: skip heavy local runs.') < seen_parent[0].index('Repo rule: use uv.')
    assert 'path="~/.claude/CLAUDE.md"' in seen_parent[0]
    assert seen_self[0].count('Global rule: skip heavy local runs.') == 1
    assert seen_self[0].index('Global rule: skip heavy local runs.') < seen_self[0].index('Repo rule: use uv.')


_FILES_SENTENCE = "Instruction files (AGENTS.override.md, AGENTS.md, CLAUDE.md, .claude/CLAUDE.md) for the project, if any, are already in your context; don't search for them."
_NESTED_SENTENCE = (
    "A subdirectory's instruction files are added to your context "
    'the first time you read, list, write or edit something in it.'
)


async def _stock_instructions(tmp_path: Path, plugin_settings: dict[str, dict[str, JsonValue]] | None = None) -> str:
    (tmp_path / 'AGENTS.md').write_text('Project rules.')
    seen: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(info.instructions or '')
        yield 'ok'

    async with open_stock_agent(
        workspace=tmp_path, model=FunctionModel(stream_function=stream), plugin_settings=plugin_settings
    ) as agent:
        await agent.run('hi')
    return seen[0]


async def test_instructions_say_where_the_project_is_and_that_its_instruction_files_are_loaded(
    tmp_path: Path,
) -> None:
    """`coder` sets `repo_context: false`, so the `repo_context` plugin says what `Coder` would have said."""
    instructions = await _stock_instructions(tmp_path)
    assert 'Project rules.' in instructions
    assert instructions.count(_FILES_SENTENCE) == 1
    assert instructions.count(_NESTED_SENTENCE) == 1
    assert instructions.count(f'The working directory is `{tmp_path}`.') == 1


async def test_instruction_file_sentences_follow_the_repo_context_plugin(tmp_path: Path) -> None:
    pointer = await _stock_instructions(tmp_path, {'repo_context': {'nested_inject': 'pointer'}})
    assert pointer.count(_FILES_SENTENCE) == 1
    assert _NESTED_SENTENCE not in pointer
    untraversed = await _stock_instructions(tmp_path, {'repo_context': {'nested_traversal': False}})
    assert untraversed.count(_FILES_SENTENCE) == 1
    assert _NESTED_SENTENCE not in untraversed


async def test_no_instruction_file_sentences_without_the_repo_context_plugin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        stock_agent,
        'STOCK_PLUGINS',
        tuple(plugin for plugin in stock_agent.STOCK_PLUGINS if plugin.id != 'repo_context'),
    )
    instructions = await _stock_instructions(tmp_path)
    assert 'Project rules.' not in instructions
    assert _FILES_SENTENCE not in instructions
    assert _NESTED_SENTENCE not in instructions


async def test_stock_agent_closes_codex_providers_on_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`open_configured_stock_agent` (used by `open_stock_agent` and `pax acp --stock`) closes cached Codex providers on exit.

    Not a VCR test: loading missing credentials fails before any wire request; we assert the HTTP client closes on exit.
    """
    captured: list[OpenAICodexProvider] = []
    real_resolve = ModelResolver.resolve

    async def capturing_resolve(self: ModelResolver, name: str) -> object:
        result = await real_resolve(self, name)
        if isinstance(result, OpenAICodexModel) and isinstance(result.provider, OpenAICodexProvider):
            captured.append(result.provider)
        return result

    monkeypatch.setattr(ModelResolver, 'resolve', capturing_resolve)
    async with open_configured_stock_agent(workspace=tmp_path, model='test') as agent:
        with override_allow_model_requests(True), pytest.raises(UserError, match='Codex is not connected'):
            await agent.run('hello', model='openai-codex:gpt-5')
        assert len(captured) == 1 and not captured[0].client.is_closed()
        # Resolve the default (non-Codex) model too, covering the non-Codex branch.
        await agent.run('hello', model='test')
    assert captured[0].client.is_closed()
